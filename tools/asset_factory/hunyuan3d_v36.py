#!/usr/bin/env python3
"""Tencent Hunyuan3D 3.6 (`hy-3d-3.6`) Cloud API Client for Nomos Engine.

Pure Python stdlib client supporting:
  - Primary: Tencent Cloud TokenHub (`--provider tokenhub`, default `--region cn`
    -> `https://tokenhub.tencentmaas.com`, `--region intl` -> `https://tokenhub-intl.tencentcloudmaas.com`)
  - Optional: `fal.ai` (`--provider fal`) and `Replicate` (`--provider replicate`)

Credentials are loaded from environment variables or a gitignored local `.env` file
(`TOKENHUB_API_KEY`, `FAL_KEY`, `REPLICATE_API_TOKEN`) and are never logged.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import mimetypes
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_OUT = Path("target/nomos_preview/raw_scans/ai_lion_v36_raw.glb")
TOKENHUB_URLS = {
    "cn": "https://tokenhub.tencentmaas.com",
    "intl": "https://tokenhub-intl.tencentcloudmaas.com",
}
FAL_IMAGE_TO_3D_URL = "https://queue.fal.run/hunyuan-3d/v3.6/image-to-3d"
REPLICATE_PRED_URL = "https://api.replicate.com/v1/models/tencent/hunyuan-3d-3.6/predictions"
BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"

ACTIVE_STATES = {"queued", "pending", "running", "processing", "in_progress", "in_queue", "starting", "wait", "run"}
SUCCESS_STATES = {"succeeded", "success", "done", "completed"}
FAILURE_STATES = {"failed", "error", "canceled", "cancelled"}


def _load_dotenv(env_path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not env_path.is_file():
        return parsed
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            parsed[k] = v
    return parsed


def _get_secret(name: str, dotenv_paths: list[Path] | None = None) -> str | None:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    if os.environ.get("NOMOS_NO_DOTENV") == "1":
        return None
    paths = dotenv_paths if dotenv_paths is not None else [Path(".env"), Path(__file__).resolve().parents[2] / ".env"]
    for p in paths:
        vals = _load_dotenv(p)
        if vals.get(name):
            return vals[name]
    return None


def _redact_payload(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in ("image_base64", "image") and isinstance(v, str) and len(v) > 80:
                out[k] = f"<base64: {len(v)} chars>"
            elif k == "image_url" and isinstance(v, str) and v.startswith("data:"):
                out[k] = f"<data-uri: {len(v)} chars>"
            elif "key" in k.lower() or "token" in k.lower() or "secret" in k.lower() or "authorization" in k.lower():
                out[k] = "<redacted>"
            else:
                out[k] = _redact_payload(v)
        return out
    if isinstance(obj, list):
        return [_redact_payload(x) for x in obj]
    return obj


def _http_json(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:800]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code} from {url}: {err_body}") from e


def _encode_image(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return b64, f"data:{mime};base64,{b64}"


def _extract_urls(obj: Any) -> list[str]:
    urls: list[str] = []
    if isinstance(obj, str) and (obj.startswith("http://") or obj.startswith("https://")):
        urls.append(obj)
    elif isinstance(obj, dict):
        # Prioritize explicit model media containers first.
        for key in ("media_urls", "result_file_3ds", "model_mesh", "glb", "url", "result", "data", "output"):
            if key in obj:
                urls.extend(_extract_urls(obj[key]))
        for key, val in obj.items():
            if key not in ("media_urls", "result_file_3ds", "model_mesh", "glb", "url", "result", "data", "output"):
                urls.extend(_extract_urls(val))
    elif isinstance(obj, list):
        for item in obj:
            urls.extend(_extract_urls(item))
    return urls


def _pick_asset_url(payload: dict[str, Any]) -> str | None:
    candidates = _extract_urls(payload)
    seen: set[str] = set()
    unique: list[str] = []
    for u in candidates:
        if u not in seen:
            seen.add(u)
            unique.append(u)
    for u in unique:
        path_l = u.split("?", 1)[0].lower()
        if path_l.endswith(".glb"):
            return u
    for u in unique:
        path_l = u.split("?", 1)[0].lower()
        if path_l.endswith(".zip"):
            return u
    for u in unique:
        if any(k in u.lower() for k in ("glb", "model", "3d", "media")):
            return u
    return None


def _extract_status(payload: dict[str, Any]) -> str:
    for node in (payload, payload.get("data") if isinstance(payload.get("data"), dict) else {}):
        s = node.get("status") or node.get("state")
        if isinstance(s, str) and s.strip():
            return s.strip().lower()
    return ""


def _extract_job_id(payload: dict[str, Any]) -> str | None:
    for node in (payload, payload.get("data") if isinstance(payload.get("data"), dict) else {}):
        for k in ("id", "job_id", "task_id"):
            val = node.get(k)
            if val is not None and str(val).strip():
                return str(val).strip()
    return None


def validate_glb_bytes(data: bytes) -> dict[str, Any]:
    if len(data) < 20:
        raise ValueError(f"GLB too short ({len(data)} bytes)")
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise ValueError(f"Invalid GLB magic {hex(magic)} (expected 0x46546c67)")
    if version != 2:
        raise ValueError(f"Unsupported glTF version {version} (expected 2)")
    if total_len != len(data):
        raise ValueError(f"GLB declared length {total_len} != actual {len(data)}")
    jlen, jtype = struct.unpack_from("<II", data, 12)
    if jtype != 0x4E4F534A:
        raise ValueError(f"First GLB chunk is not JSON ({hex(jtype)})")
    doc = json.loads(data[20:20 + jlen].decode("utf-8"))
    verts = 0
    tris = 0
    accessors = doc.get("accessors", [])
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is not None and pos_idx < len(accessors):
                verts += int(accessors[pos_idx].get("count", 0))
            ind_idx = prim.get("indices")
            if ind_idx is not None and ind_idx < len(accessors):
                tris += int(accessors[ind_idx].get("count", 0)) // 3
            elif pos_idx is not None and pos_idx < len(accessors):
                tris += int(accessors[pos_idx].get("count", 0)) // 3
    return {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "meshes": len(doc.get("meshes", [])),
        "materials": len(doc.get("materials", [])),
        "images": len(doc.get("images", [])),
        "verts": verts,
        "tris": tris,
    }


def _download_glb(url: str, out_path: Path, timeout: int = 180) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "NomosEngine/2.0"})
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    # Automatically unpack `.zip` containing `.glb` if upstream returns an archive.
    if raw[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            glb_names = [n for n in zf.namelist() if n.lower().endswith(".glb")]
            if not glb_names:
                raise RuntimeError(f"ZIP from {url} contains no .glb files: {zf.namelist()[:10]}")
            glb_names.sort(key=lambda n: zf.getinfo(n).file_size, reverse=True)
            glb_bytes = zf.read(glb_names[0])
    else:
        glb_bytes = raw
    stats = validate_glb_bytes(glb_bytes)
    tmp_path.write_bytes(glb_bytes)
    tmp_path.replace(out_path)
    return stats


def _build_tokenhub_submit(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    base = (args.base_url or _get_secret("TOKENHUB_BASE_URL") or TOKENHUB_URLS[args.region]).rstrip("/")
    url = f"{base}/v1/api/3d/submit"
    payload: dict[str, Any] = {
        "model": args.model,
        "result_format": "GLB",
        "generate_type": args.generate_type,
    }
    if args.generate_type == "Normal":
        payload["enable_pbr"] = not args.no_pbr
    if args.face_count is not None:
        payload["face_count"] = args.face_count
    if args.prompt:
        payload["prompt"] = args.prompt
    if args.image_url:
        payload["image_url"] = args.image_url
    elif args.image:
        b64, _ = _encode_image(Path(args.image))
        payload["image_base64"] = b64
    return url, payload


def _run_tokenhub(args: argparse.Namespace, api_key: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    base = (args.base_url or _get_secret("TOKENHUB_BASE_URL") or TOKENHUB_URLS[args.region]).rstrip("/")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "NomosEngine/2.0",
    }
    if args.resume_job:
        job_id = args.resume_job
        print(f"[hy3d-3.6] resuming TokenHub job id={job_id} on {base}", flush=True)
    else:
        submit_url, payload = _build_tokenhub_submit(args)
        print(f"[hy3d-3.6] POST {submit_url} model={payload['model']} pbr={payload.get('enable_pbr', False)}", flush=True)
        sub_resp = _http_json("POST", submit_url, headers, payload, timeout=120)
        sub_st = _extract_status(sub_resp)
        if sub_st in FAILURE_STATES:
            raise RuntimeError(f"TokenHub submit failed ({sub_st}): {json.dumps(sub_resp, ensure_ascii=False)[:800]}")
        job_id = _extract_job_id(sub_resp)
        if not job_id:
            raise RuntimeError(f"TokenHub submit returned no job id: {json.dumps(sub_resp, ensure_ascii=False)[:600]}")
        print(f"[hy3d-3.6] submitted job_id={job_id} status={sub_st or 'queued'}", flush=True)

    query_url = f"{base}/v1/api/3d/query"
    deadline = time.monotonic() + args.timeout
    last_resp: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last_resp = _http_json("POST", query_url, headers, {"model": args.model, "id": job_id}, timeout=60)
        st = _extract_status(last_resp)
        print(f"[hy3d-3.6] poll id={job_id} status={st or 'unknown'}", flush=True)
        if st in SUCCESS_STATES:
            asset_url = _pick_asset_url(last_resp)
            if not asset_url:
                raise RuntimeError(f"Job {job_id} succeeded without downloadable GLB/ZIP URL: {json.dumps(last_resp)[:600]}")
            return job_id, last_resp, {"provider": "tokenhub", "region": args.region, "base_url": base, "asset_url": asset_url}
        if st in FAILURE_STATES:
            raise RuntimeError(f"Job {job_id} failed ({st}): {json.dumps(last_resp)[:800]}")
        if st and st not in ACTIVE_STATES:
            raise RuntimeError(f"Job {job_id} returned unexpected status '{st}': {json.dumps(last_resp)[:600]}")
        time.sleep(args.poll_interval)
    raise TimeoutError(f"Timed out after {args.timeout}s waiting for TokenHub job {job_id}")


def _run_fal(args: argparse.Namespace, api_key: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    headers = {
        "Authorization": f"Key {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "NomosEngine/2.0",
    }
    if args.resume_job:
        status_url = f"{FAL_IMAGE_TO_3D_URL}/requests/{args.resume_job}/status"
        response_url = f"{FAL_IMAGE_TO_3D_URL}/requests/{args.resume_job}"
        job_id = args.resume_job
    else:
        _, data_uri = _encode_image(Path(args.image)) if args.image else ("", "")
        payload: dict[str, Any] = {"image_url": args.image_url or data_uri, "enable_pbr": not args.no_pbr}
        if args.face_count is not None:
            payload["face_count"] = args.face_count
        sub_resp = _http_json("POST", FAL_IMAGE_TO_3D_URL, headers, payload, timeout=120)
        job_id = str(sub_resp.get("request_id", ""))
        status_url = str(sub_resp.get("status_url", ""))
        response_url = str(sub_resp.get("response_url", ""))
        if not job_id or not status_url:
            raise RuntimeError(f"fal.ai submit failed: {json.dumps(sub_resp)[:600]}")
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        st_resp = _http_json("GET", status_url, headers, None, timeout=60)
        st = _extract_status(st_resp)
        print(f"[hy3d-3.6] fal poll id={job_id} status={st}", flush=True)
        if st in SUCCESS_STATES:
            res = _http_json("GET", response_url, headers, None, timeout=60)
            asset_url = _pick_asset_url(res)
            if not asset_url:
                raise RuntimeError(f"fal.ai response had no GLB URL: {json.dumps(res)[:600]}")
            return job_id, res, {"provider": "fal", "asset_url": asset_url}
        if st in FAILURE_STATES:
            raise RuntimeError(f"fal.ai job {job_id} failed: {json.dumps(st_resp)[:600]}")
        time.sleep(args.poll_interval)
    raise TimeoutError(f"Timed out after {args.timeout}s waiting for fal.ai job {job_id}")


def _run_replicate(args: argparse.Namespace, api_key: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "NomosEngine/2.0",
    }
    if args.resume_job:
        poll_url = f"https://api.replicate.com/v1/predictions/{args.resume_job}"
        job_id = args.resume_job
    else:
        _, data_uri = _encode_image(Path(args.image)) if args.image else ("", "")
        inp: dict[str, Any] = {
            "enable_pbr": not args.no_pbr,
            "generate_type": args.generate_type,
        }
        if args.image_url or data_uri:
            inp["image"] = args.image_url or data_uri
        if args.prompt:
            inp["prompt"] = args.prompt
        if args.face_count is not None:
            inp["face_count"] = args.face_count
        sub_resp = _http_json("POST", REPLICATE_PRED_URL, headers, {"input": inp}, timeout=120)
        job_id = str(sub_resp.get("id", ""))
        poll_url = str(sub_resp.get("urls", {}).get("get", ""))
        if not job_id or not poll_url:
            raise RuntimeError(f"Replicate submit failed: {json.dumps(sub_resp)[:600]}")
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        res = _http_json("GET", poll_url, headers, None, timeout=60)
        st = _extract_status(res)
        print(f"[hy3d-3.6] replicate poll id={job_id} status={st}", flush=True)
        if st in SUCCESS_STATES:
            asset_url = _pick_asset_url(res)
            if not asset_url:
                raise RuntimeError(f"Replicate response had no GLB URL: {json.dumps(res)[:600]}")
            return job_id, res, {"provider": "replicate", "asset_url": asset_url}
        if st in FAILURE_STATES:
            raise RuntimeError(f"Replicate job {job_id} failed: {json.dumps(res)[:600]}")
        time.sleep(args.poll_interval)
    raise TimeoutError(f"Timed out after {args.timeout}s waiting for Replicate job {job_id}")


def _make_minimal_triangle_glb() -> bytes:
    """Constructs a minimal valid binary glTF 2.0 triangle (3 verts, 1 tri) for --self-test."""
    verts = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    indices = struct.pack("<3H", 0, 1, 2) + b"\x00\x00"
    bin_chunk = verts + indices
    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(verts), "target": 34962},
            {"buffer": 0, "byteOffset": len(verts), "byteLength": 6, "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    jbytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    jbytes += b" " * ((4 - len(jbytes) % 4) % 4)
    total = 12 + 8 + len(jbytes) + 8 + len(bin_chunk)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(jbytes), 0x4E4F534A)
        + jbytes
        + struct.pack("<II", len(bin_chunk), 0x004E4942)
        + bin_chunk
    )


def _run_self_test() -> int:
    mock_glb = _make_minimal_triangle_glb()
    state: dict[str, Any] = {"polls": 0, "submit_headers": {}, "submit_body": {}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/v1/api/3d/submit":
                state["submit_headers"] = dict(self.headers)
                state["submit_body"] = body
                self._send_json(200, {"id": "mock-job-36", "status": "queued"})
            elif self.path == "/v1/api/3d/query":
                state["polls"] += 1
                if state["polls"] == 1:
                    self._send_json(200, {"id": body.get("id"), "status": "queued"})
                elif state["polls"] == 2:
                    self._send_json(200, {"id": body.get("id"), "status": "running"})
                else:
                    port = self.server.server_address[1]
                    self._send_json(
                        200,
                        {
                            "id": body.get("id"),
                            "status": "succeeded",
                            "result": {"media_urls": [f"http://127.0.0.1:{port}/assets/mock.glb"]},
                        },
                    )
            else:
                self._send_json(404, {"error": "unknown endpoint"})

        def do_GET(self) -> None:
            if self.path == "/assets/mock.glb":
                self.send_response(200)
                self.send_header("Content-Type", "model/gltf-binary")
                self.send_header("Content-Length", str(len(mock_glb)))
                self.end_headers()
                self.wfile.write(mock_glb)
            else:
                self._send_json(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="nomos_hy3d_test_") as td:
            td_p = Path(td)
            fake_img = td_p / "ref.png"
            fake_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
            out_glb = td_p / "out.glb"
            script = str(Path(__file__).resolve())

            # 1. Verify missing API key fails fast with exit code 2 (isolated from repo .env).
            env_clean = {k: v for k, v in os.environ.items() if k not in ("TOKENHUB_API_KEY", "FAL_KEY", "REPLICATE_API_TOKEN")}
            env_clean["NOMOS_NO_DOTENV"] = "1"
            r_miss = subprocess.run(
                [sys.executable, script, "--image", str(fake_img), "--out", str(out_glb)],
                cwd=td, env=env_clean, capture_output=True, text=True,
            )
            assert r_miss.returncode == 2, f"expected exit 2 without key, got {r_miss.returncode}: {r_miss.stderr}"

            # 2. Verify --dry-run redacts auth & outputs hy-3d-3.6 payload cleanly.
            r_dry = subprocess.run(
                [sys.executable, script, "--dry-run", "--image", str(fake_img), "--out", str(out_glb)],
                cwd=td, env=env_clean, capture_output=True, text=True,
            )
            assert r_dry.returncode == 0, f"dry-run failed: {r_dry.stderr}"
            assert "hy-3d-3.6" in r_dry.stdout and "<redacted>" in r_dry.stdout and "<base64:" in r_dry.stdout

            # 3. Full mock HTTP roundtrip (submit -> queued -> running -> succeeded -> GLB download & validate).
            env_mock = dict(env_clean, TOKENHUB_API_KEY="mock-secret-key-do-not-leak")
            r_ok = subprocess.run(
                [
                    sys.executable, script,
                    "--base-url", f"http://127.0.0.1:{port}",
                    "--poll-interval", "0.05",
                    "--image", str(fake_img),
                    "--out", str(out_glb),
                ],
                cwd=td, env=env_mock, capture_output=True, text=True,
            )
            assert r_ok.returncode == 0, f"mock roundtrip failed:\n{r_ok.stdout}\n{r_ok.stderr}"
            assert "mock-secret-key-do-not-leak" not in r_ok.stdout + r_ok.stderr
            assert state["submit_headers"].get("Authorization") == "Bearer mock-secret-key-do-not-leak"
            sb = state["submit_body"]
            assert sb["model"] == "hy-3d-3.6", sb
            assert sb["enable_pbr"] is True, sb
            assert sb["result_format"] == "GLB", sb
            assert len(sb["image_base64"]) > 0, sb
            assert state["polls"] == 3, state["polls"]
            stats = validate_glb_bytes(out_glb.read_bytes())
            assert stats["verts"] == 3 and stats["tris"] == 1, stats
            meta_p = out_glb.with_suffix(out_glb.suffix + ".meta.json")
            assert meta_p.exists() and "mock-secret-key-do-not-leak" not in meta_p.read_text(encoding="utf-8")
            print(f"[self-test] PASS: missing-key=2, dry-run=OK, mock-roundtrip=OK (polls=3, verts=3, tris=1)")
            return 0
    finally:
        srv.shutdown()
        srv.server_close()


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tencent Hunyuan3D 3.6 (hy-3d-3.6) Cloud API client")
    ap.add_argument("--provider", choices=("tokenhub", "fal", "replicate"), default="tokenhub")
    ap.add_argument("--region", choices=("cn", "intl"), default="cn", help="TokenHub endpoint region")
    ap.add_argument("--base-url", default=None, help="Override TokenHub base URL")
    ap.add_argument("--model", default="hy-3d-3.6", help="Model id (hy-3d-3.6 | hy-3d-3.6-flash | hy-3d-3.1 | hy-3d-3.0)")
    ap.add_argument("--generate-type", choices=("Normal", "Geometry"), default="Normal")
    ap.add_argument("--no-pbr", action="store_true", help="Disable PBR maps generation")
    ap.add_argument("--face-count", type=int, default=None, help="Optional target face count (up to 1500000-2000000)")
    ap.add_argument("--prompt", default=None, help="Optional text prompt")
    ap.add_argument("--image", default=None, help="Local reference image path")
    ap.add_argument("--image-url", default=None, help="Public reference image URL")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output GLB path")
    ap.add_argument("--resume-job", default=None, help="Resume polling an existing job id")
    ap.add_argument("--poll-interval", type=float, default=5.0, help="Seconds between status polls")
    ap.add_argument("--timeout", type=int, default=900, help="Max poll wait seconds")
    ap.add_argument("--dry-run", action="store_true", help="Print sanitized request payload and exit 0")
    ap.add_argument("--ingest-lion", action="store_true", help="Auto-run Blender ingest_scanned_assets.py --only-lion")
    ap.add_argument("--self-test", action="store_true", help="Run built-in mock HTTP end-to-end test")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    if args.self_test:
        return _run_self_test()

    if not args.resume_job and not args.image and not args.image_url and not args.prompt:
        print("error: provide --image, --image-url, --prompt, or --resume-job", file=sys.stderr)
        return 2

    if args.dry_run:
        if args.provider == "tokenhub":
            url, payload = _build_tokenhub_submit(args)
            info = {"provider": "tokenhub", "region": args.region, "method": "POST", "url": url, "headers": {"Authorization": "Bearer <redacted>", "Content-Type": "application/json"}, "payload": _redact_payload(payload), "out": args.out}
        elif args.provider == "fal":
            info = {"provider": "fal", "method": "POST", "url": FAL_IMAGE_TO_3D_URL, "headers": {"Authorization": "Key <redacted>"}, "payload": {"image_url": args.image_url or "<data-uri>", "enable_pbr": not args.no_pbr}, "out": args.out}
        else:
            info = {"provider": "replicate", "method": "POST", "url": REPLICATE_PRED_URL, "headers": {"Authorization": "Bearer <redacted>"}, "payload": {"input": {"image": args.image_url or "<data-uri>", "enable_pbr": not args.no_pbr, "generate_type": args.generate_type}}, "out": args.out}
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    key_name = {"tokenhub": "TOKENHUB_API_KEY", "fal": "FAL_KEY", "replicate": "REPLICATE_API_TOKEN"}[args.provider]
    api_key = _get_secret(key_name)
    if not api_key:
        print(
            f"error: missing API credential '{key_name}'.\n"
            f"Set it via environment variable (`export {key_name}=...`) or add `{key_name}=...` to a local gitignored `.env` file.",
            file=sys.stderr,
        )
        return 2

    if args.provider == "tokenhub":
        job_id, raw_resp, meta_extra = _run_tokenhub(args, api_key)
    elif args.provider == "fal":
        job_id, raw_resp, meta_extra = _run_fal(args, api_key)
    else:
        job_id, raw_resp, meta_extra = _run_replicate(args, api_key)

    out_path = Path(args.out).resolve()
    stats = _download_glb(meta_extra["asset_url"], out_path)
    meta = {
        "job_id": job_id,
        "model": args.model,
        "generate_type": args.generate_type,
        "enable_pbr": (not args.no_pbr) if args.generate_type == "Normal" else False,
        **meta_extra,
        "glb_stats": stats,
        "response_status": _extract_status(raw_resp),
    }
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[hy3d-3.6] SAVED {out_path} | verts={stats['verts']} tris={stats['tris']} "
        f"mats={stats['materials']} imgs={stats['images']} bytes={stats['bytes']}",
        flush=True,
    )
    print(f"[hy3d-3.6] metadata -> {meta_path}", flush=True)

    if args.ingest_lion:
        ingest_py = Path(__file__).resolve().parent / "ingest_scanned_assets.py"
        cmd = [BLENDER_BIN, "--background", "--python", str(ingest_py), "--", "--only-lion", "--lion", str(out_path)]
        print(f"[hy3d-3.6] chaining Blender ingest: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
