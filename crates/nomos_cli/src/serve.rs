//! Built-in pure-Rust local static HTTP/1.1 server (`nomos serve`) for WebGPU `<25 MiB`
//! instant-play bundles in Chrome and Safari.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates (`std::net::TcpListener`), and zero
//! reverse dependencies on `cartridges/*` or `tools/*`.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

pub(crate) const DEFAULT_SERVE_DIR: &str = "target/nomos_web_dist";
pub(crate) const DEFAULT_SERVE_HOST: &str = "127.0.0.1";
pub(crate) const DEFAULT_SERVE_PORT: u16 = 8080;

const MAX_REQUEST_HEADER_BYTES: u64 = 16 * 1024;
const MAX_HEADER_LINES: usize = 64;
const READ_TIMEOUT: Duration = Duration::from_secs(5);
const WRITE_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ServeArgs {
    pub dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub open_browser: bool,
}

pub(crate) fn parse_serve_args(args: &[String]) -> Result<ServeArgs, String> {
    let mut dir = PathBuf::from(DEFAULT_SERVE_DIR);
    let mut host = DEFAULT_SERVE_HOST.to_owned();
    let mut port = DEFAULT_SERVE_PORT;
    let mut open_browser = false;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--dir" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --dir".to_owned())?;
                dir = PathBuf::from(val);
                idx += 2;
            }
            "--host" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --host".to_owned())?;
                host = val.clone();
                idx += 2;
            }
            "--port" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --port".to_owned())?;
                port = val
                    .parse::<u16>()
                    .map_err(|err| format!("Invalid --port '{val}': {err}"))?;
                idx += 2;
            }
            "--open" => {
                open_browser = true;
                idx += 1;
            }
            other => {
                return Err(format!(
                    "Unknown option '{other}' for `nomos serve`.\nUsage: nomos serve [--dir <dir>] [--host <addr>] [--port <port>] [--open]"
                ));
            }
        }
    }

    Ok(ServeArgs {
        dir,
        host,
        port,
        open_browser,
    })
}

/// Maps WebGPU bundle file extensions to exact Chrome & Safari MIME types.
/// `.wasm` MUST be `application/wasm` for `WebAssembly.instantiateStreaming`.
pub(crate) fn mime_type_for_path(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);

    match ext.as_deref() {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("wgsl" | "ron" | "txt") => "text/plain; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("bin" | "ktx2") => "application/octet-stream",
        Some("css") => "text/css; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        _ => "application/octet-stream",
    }
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_utf8(input: &str) -> Option<String> {
    let raw = input.as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut idx = 0;
    while idx < raw.len() {
        if raw[idx] == b'%' {
            if idx + 2 >= raw.len() {
                return None;
            }
            let hi = hex_nibble(raw[idx + 1])?;
            let lo = hex_nibble(raw[idx + 2])?;
            out.push((hi << 4) | lo);
            idx += 3;
        } else {
            out.push(raw[idx]);
            idx += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Resolves an HTTP request target strictly inside an already-canonicalized `canonical_root`.
/// Rejects path traversal (`..`), null bytes, backslashes, non-origin targets, and symlink escapes.
pub(crate) fn resolve_request_path_in_canonical_root(
    canonical_root: &Path,
    raw_target: &str,
) -> Option<PathBuf> {
    if raw_target.is_empty() || raw_target.contains('\0') {
        return None;
    }

    // Strip query string (`?t=...`) and any fragment (`#...`).
    let without_query = raw_target
        .split_once('?')
        .map_or(raw_target, |(path, _)| path);
    let without_fragment = without_query
        .split_once('#')
        .map_or(without_query, |(path, _)| path);

    if !without_fragment.starts_with('/') {
        return None;
    }

    let decoded = percent_decode_utf8(without_fragment)?;
    if decoded.contains('\0') || decoded.contains('\\') {
        return None;
    }

    let rel = decoded.strip_prefix('/')?;
    if rel.starts_with('/') {
        return None;
    }

    let mut safe_rel = PathBuf::new();
    if rel.is_empty() {
        safe_rel.push("index.html");
    } else {
        for segment in rel.split('/') {
            if segment == ".." {
                return None;
            }
        }
        for comp in Path::new(rel).components() {
            match comp {
                Component::Normal(part) => safe_rel.push(part),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
            }
        }
        if safe_rel.as_os_str().is_empty() {
            safe_rel.push("index.html");
        }
    }

    let mut candidate = canonical_root.join(&safe_rel);
    if candidate.is_dir() {
        candidate = candidate.join("index.html");
    }

    let canonical_target = fs::canonicalize(&candidate).ok()?;
    if !canonical_target.starts_with(canonical_root) || !canonical_target.is_file() {
        return None;
    }
    Some(canonical_target)
}

/// Resolves an HTTP request target strictly inside `root_dir` (canonicalizing `root_dir` first).
#[cfg(test)]
pub(crate) fn resolve_request_path(root_dir: &Path, raw_target: &str) -> Option<PathBuf> {
    let canonical_root = fs::canonicalize(root_dir).ok()?;
    resolve_request_path_in_canonical_root(&canonical_root, raw_target)
}

fn write_http_response(
    stream: &mut TcpStream,
    status_line: &str,
    content_type: &str,
    extra_header: Option<&str>,
    body: &[u8],
    is_head: bool,
) {
    let mut header = format!(
        "HTTP/1.1 {status_line}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\n\
         Cross-Origin-Embedder-Policy: require-corp\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Connection: close\r\n",
        body.len()
    );
    if let Some(extra) = extra_header {
        header.push_str(extra);
        header.push_str("\r\n");
    }
    header.push_str("\r\n");

    if stream.write_all(header.as_bytes()).is_err() {
        return;
    }
    if !is_head && !body.is_empty() && stream.write_all(body).is_err() {
        return;
    }
    let _ = stream.flush();
}

fn handle_connection(mut stream: TcpStream, canonical_root: Arc<PathBuf>, log_requests: bool) {
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
    let _ = stream.set_nodelay(true);

    let mut request_line = String::new();
    {
        let mut reader = BufReader::new((&mut stream).take(MAX_REQUEST_HEADER_BYTES));
        let bytes_read = match reader.read_line(&mut request_line) {
            Ok(n) => n,
            Err(_) => return,
        };
        if bytes_read == 0 {
            return;
        }
        // Drain remaining request headers until the empty separator line so browsers do not
        // observe a TCP RST while still flushing headers on close.
        let mut line = String::new();
        for _ in 0..MAX_HEADER_LINES {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if line == "\r\n" || line == "\n" {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    }

    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split_ascii_whitespace();
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        write_http_response(
            &mut stream,
            "400 Bad Request",
            "text/plain; charset=utf-8",
            None,
            b"400 Bad Request\n",
            false,
        );
        return;
    };

    if !version.starts_with("HTTP/") {
        write_http_response(
            &mut stream,
            "400 Bad Request",
            "text/plain; charset=utf-8",
            None,
            b"400 Bad Request\n",
            false,
        );
        return;
    }

    let is_head = match method {
        "GET" => false,
        "HEAD" => true,
        _ => {
            if log_requests {
                println!("  [405] {method} {target}");
            }
            write_http_response(
                &mut stream,
                "405 Method Not Allowed",
                "text/plain; charset=utf-8",
                Some("Allow: GET, HEAD"),
                b"405 Method Not Allowed\n",
                false,
            );
            return;
        }
    };

    let Some(resolved_path) = resolve_request_path_in_canonical_root(&canonical_root, target)
    else {
        if log_requests {
            println!("  [404] {method} {target}");
        }
        write_http_response(
            &mut stream,
            "404 Not Found",
            "text/plain; charset=utf-8",
            None,
            b"404 Not Found\n",
            is_head,
        );
        return;
    };

    let body = match fs::read(&resolved_path) {
        Ok(bytes) => bytes,
        Err(_) => {
            if log_requests {
                println!("  [404] {method} {target}");
            }
            write_http_response(
                &mut stream,
                "404 Not Found",
                "text/plain; charset=utf-8",
                None,
                b"404 Not Found\n",
                is_head,
            );
            return;
        }
    };

    let mime = mime_type_for_path(&resolved_path);
    if log_requests {
        println!("  [200] {method} {target} -> {mime} ({} B)", body.len());
    }
    write_http_response(&mut stream, "200 OK", mime, None, &body, is_head);
}

pub(crate) struct StaticHttpServer {
    listener: TcpListener,
    canonical_root: Arc<PathBuf>,
    local_addr: SocketAddr,
}

impl StaticHttpServer {
    pub(crate) fn bind(host: &str, port: u16, root_dir: &Path) -> Result<Self, String> {
        let canonical_root = fs::canonicalize(root_dir).map_err(|err| {
            format!(
                "Directory '{}' is not accessible: {err}",
                root_dir.display()
            )
        })?;
        if !canonical_root.is_dir() {
            return Err(format!(
                "'{}' is not a directory.",
                canonical_root.display()
            ));
        }

        let listener = TcpListener::bind((host, port))
            .map_err(|err| format!("Failed binding TCP listener on {host}:{port}: {err}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|err| format!("Failed reading listener local address: {err}"))?;

        Ok(Self {
            listener,
            canonical_root: Arc::new(canonical_root),
            local_addr,
        })
    }

    pub(crate) fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub(crate) fn root_dir(&self) -> &Path {
        self.canonical_root.as_path()
    }

    /// Serves incoming HTTP/1.1 requests with one worker thread per connection so Chrome and
    /// Safari parallel `fetch()` calls never suffer head-of-line blocking.
    /// When `max_connections` is `Some(n)`, accepts `n` connections and joins all worker threads.
    pub(crate) fn serve_connections(&self, max_connections: Option<usize>, log_requests: bool) {
        let mut handles = Vec::new();
        let mut accepted = 0usize;

        for incoming in self.listener.incoming() {
            let stream = match incoming {
                Ok(s) => s,
                Err(err) => {
                    if log_requests {
                        eprintln!("[nomos serve] accept warning: {err}");
                    }
                    continue;
                }
            };

            let root = Arc::clone(&self.canonical_root);
            let handle = thread::spawn(move || {
                handle_connection(stream, root, log_requests);
            });

            if let Some(limit) = max_connections {
                handles.push(handle);
                accepted += 1;
                if accepted >= limit {
                    break;
                }
            }
        }

        for handle in handles {
            let _ = handle.join();
        }
    }
}

fn format_listen_url(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("http://[{host}]:{port}/")
    } else {
        format!("http://{host}:{port}/")
    }
}

#[cfg(target_os = "macos")]
fn launch_browser(url: &str) {
    if let Err(err) = std::process::Command::new("open").arg(url).spawn() {
        eprintln!("[nomos serve] Could not auto-open browser for {url}: {err}");
    }
}

#[cfg(not(target_os = "macos"))]
fn launch_browser(url: &str) {
    println!("  Note: --open auto-launch is macOS-only; open {url} in Chrome or Safari.");
}

/// Executes `nomos serve [--dir <dir>] [--host <addr>] [--port <port>] [--open]`.
pub(crate) fn run_serve(args: &[String]) -> ExitCode {
    let opts = match parse_serve_args(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("[nomos serve] {msg}");
            return ExitCode::from(2);
        }
    };

    if !opts.dir.is_dir() {
        eprintln!(
            "[nomos serve] Directory '{}' does not exist or is not a directory.\n\
             Distill a WebGPU bundle first with:\n  \
             cargo build -p wasm_web_guest --target wasm32-unknown-unknown --release\n  \
             cargo run -p nomos_cli -- cook",
            opts.dir.display()
        );
        return ExitCode::FAILURE;
    }

    let server = match StaticHttpServer::bind(&opts.host, opts.port, &opts.dir) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[nomos serve] {err}");
            return ExitCode::FAILURE;
        }
    };

    let bound_port = server.local_addr().port();
    let url = format_listen_url(&opts.host, bound_port);

    println!("================================================================");
    println!(" Nomos Serve — Local WebGPU <25 MiB Instant-Play Static Server");
    println!("================================================================");
    println!("  Root Dir  : {}", server.root_dir().display());
    println!("  URL       : {url}");
    println!("  Headers   : COOP=same-origin | COEP=require-corp | Cache-Control=no-store");
    println!("  WASM MIME : .wasm -> application/wasm (instantiateStreaming ready)");
    if !server.root_dir().join("index.html").is_file() {
        println!("  Warning   : index.html not found in root dir (run `nomos cook` first).");
    }
    println!("  Press Ctrl+C to stop.");
    println!("----------------------------------------------------------------");

    if opts.open_browser {
        launch_browser(&url);
    }

    server.serve_connections(None, true);
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn make_temp_dir(tag: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nomos_serve_test_{tag}_{}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp serve test dir");
        dir
    }

    fn send_raw_http(addr: SocketAddr, req: &str) -> Vec<u8> {
        let mut stream = TcpStream::connect(addr).expect("connect to ephemeral server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        stream.write_all(req.as_bytes()).expect("write request");
        stream.flush().expect("flush request");

        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).expect("read full response");
        resp
    }

    fn split_http_response(raw: &[u8]) -> (String, &[u8]) {
        let sep = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP response must contain CRLFCRLF header separator");
        // Include the final header line's terminating CRLF so every header uniformly ends in `\r\n`.
        let headers = String::from_utf8(raw[..sep + 2].to_vec()).expect("UTF-8 HTTP headers");
        let body = &raw[sep + 4..];
        (headers, body)
    }

    #[test]
    fn mime_types_match_webgpu_contract() {
        assert_eq!(
            mime_type_for_path(Path::new("index.html")),
            "text/html; charset=utf-8"
        );
        assert_eq!(
            mime_type_for_path(Path::new("nomos_webgpu.js")),
            "application/javascript; charset=utf-8"
        );
        assert_eq!(
            mime_type_for_path(Path::new("runtime.mjs")),
            "application/javascript; charset=utf-8"
        );
        assert_eq!(
            mime_type_for_path(Path::new("wasm_web_guest.wasm")),
            "application/wasm"
        );
        assert_eq!(
            mime_type_for_path(Path::new("GUEST.WASM")),
            "application/wasm"
        );
        assert_eq!(
            mime_type_for_path(Path::new("pbr_basic.wgsl")),
            "text/plain; charset=utf-8"
        );
        assert_eq!(
            mime_type_for_path(Path::new("scene.resolved.ron")),
            "text/plain; charset=utf-8"
        );
        assert_eq!(
            mime_type_for_path(Path::new("manifest.json")),
            "application/json; charset=utf-8"
        );
        assert_eq!(
            mime_type_for_path(Path::new("probes.sh.bin")),
            "application/octet-stream"
        );
        assert_eq!(
            mime_type_for_path(Path::new("atlas.ktx2")),
            "application/octet-stream"
        );
        assert_eq!(
            mime_type_for_path(Path::new("hud.css")),
            "text/css; charset=utf-8"
        );
    }

    #[test]
    fn parse_serve_args_validates_defaults_and_options() {
        let defaults = parse_serve_args(&[]).expect("default serve args");
        assert_eq!(defaults.dir, Path::new(DEFAULT_SERVE_DIR));
        assert_eq!(defaults.host, DEFAULT_SERVE_HOST);
        assert_eq!(defaults.port, DEFAULT_SERVE_PORT);
        assert!(!defaults.open_browser);

        let custom = parse_serve_args(&[
            "--dir".to_owned(),
            "target/custom_web".to_owned(),
            "--host".to_owned(),
            "0.0.0.0".to_owned(),
            "--port".to_owned(),
            "9090".to_owned(),
            "--open".to_owned(),
        ])
        .expect("custom serve args");
        assert_eq!(custom.dir, Path::new("target/custom_web"));
        assert_eq!(custom.host, "0.0.0.0");
        assert_eq!(custom.port, 9090);
        assert!(custom.open_browser);

        assert!(parse_serve_args(&["--port".to_owned(), "not_a_port".to_owned()]).is_err());
        assert!(parse_serve_args(&["--dir".to_owned()]).is_err());
        assert!(parse_serve_args(&["--bogus".to_owned()]).is_err());
    }

    #[test]
    fn path_traversal_and_query_strings_are_handled_strictly() {
        let tmp = make_temp_dir("path_guard");
        let index_path = tmp.join("index.html");
        let wasm_path = tmp.join("wasm_web_guest.wasm");
        fs::write(&index_path, b"<html>nomos</html>").expect("write index.html");
        fs::write(&wasm_path, b"\0asm\x01\0\0\0").expect("write wasm");

        let canonical_index = fs::canonicalize(&index_path).expect("canonical index");
        let canonical_wasm = fs::canonicalize(&wasm_path).expect("canonical wasm");

        // Valid mappings: `/` -> `index.html`, query strings stripped.
        assert_eq!(resolve_request_path(&tmp, "/"), Some(canonical_index.clone()));
        assert_eq!(
            resolve_request_path(&tmp, "/?cachebust=123"),
            Some(canonical_index.clone())
        );
        assert_eq!(
            resolve_request_path(&tmp, "/index.html?t=42"),
            Some(canonical_index)
        );
        assert_eq!(
            resolve_request_path(&tmp, "/wasm_web_guest.wasm?v=5"),
            Some(canonical_wasm)
        );

        // Path traversal, encoded traversal, null bytes, backslashes, and escapes MUST return None.
        assert_eq!(resolve_request_path(&tmp, "/../Cargo.toml"), None);
        assert_eq!(resolve_request_path(&tmp, "/%2e%2e/Cargo.toml"), None);
        assert_eq!(resolve_request_path(&tmp, "/%2E%2E/Cargo.toml"), None);
        assert_eq!(resolve_request_path(&tmp, "/sub/../../Cargo.toml"), None);
        assert_eq!(resolve_request_path(&tmp, "../Cargo.toml"), None);
        assert_eq!(resolve_request_path(&tmp, "//etc/passwd"), None);
        assert_eq!(resolve_request_path(&tmp, "/index.html%00.wasm"), None);
        assert_eq!(resolve_request_path(&tmp, "/..\\Cargo.toml"), None);
        assert_eq!(resolve_request_path(&tmp, "/does_not_exist.bin"), None);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ephemeral_tcp_server_serves_wasm_html_head_404_and_405() {
        let tmp = make_temp_dir("ephemeral_tcp");
        let html_body = b"<!doctype html><title>Nomos WebGPU</title>";
        // Minimal valid WebAssembly 1.0 header + empty type section.
        let wasm_body: Vec<u8> = vec![
            0x00, 0x61, 0x73, 0x6D, // \0asm
            0x01, 0x00, 0x00, 0x00, // version 1
            0x01, 0x01, 0x00, // type section, len 1, 0 types
        ];
        fs::write(tmp.join("index.html"), html_body).expect("write index.html");
        fs::write(tmp.join("wasm_web_guest.wasm"), &wasm_body).expect("write wasm");

        let server = StaticHttpServer::bind("127.0.0.1", 0, &tmp).expect("bind ephemeral port 0");
        let addr = server.local_addr();
        assert_ne!(addr.port(), 0);

        let server_thread = thread::spawn(move || {
            server.serve_connections(Some(5), false);
        });

        // 1. Parallel GET /wasm_web_guest.wasm?t=99 and GET /
        let wasm_client = thread::spawn(move || {
            send_raw_http(
                addr,
                "GET /wasm_web_guest.wasm?t=99 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            )
        });
        let html_client = thread::spawn(move || {
            send_raw_http(addr, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        });

        let wasm_resp = wasm_client.join().expect("join wasm client");
        let (wasm_hdrs, wasm_resp_body) = split_http_response(&wasm_resp);
        assert!(wasm_hdrs.starts_with("HTTP/1.1 200 OK\r\n"), "{wasm_hdrs}");
        assert!(wasm_hdrs.contains("Content-Type: application/wasm\r\n"), "{wasm_hdrs}");
        assert!(
            wasm_hdrs.contains("Cross-Origin-Opener-Policy: same-origin\r\n"),
            "{wasm_hdrs}"
        );
        assert!(
            wasm_hdrs.contains("Cross-Origin-Embedder-Policy: require-corp\r\n"),
            "{wasm_hdrs}"
        );
        assert!(wasm_hdrs.contains("Cache-Control: no-store\r\n"), "{wasm_hdrs}");
        assert!(
            wasm_hdrs.contains("X-Content-Type-Options: nosniff\r\n"),
            "{wasm_hdrs}"
        );
        assert!(wasm_hdrs.contains("Connection: close\r\n"), "{wasm_hdrs}");
        assert_eq!(wasm_resp_body, wasm_body.as_slice());

        let html_resp = html_client.join().expect("join html client");
        let (html_hdrs, html_resp_body) = split_http_response(&html_resp);
        assert!(html_hdrs.starts_with("HTTP/1.1 200 OK\r\n"), "{html_hdrs}");
        assert!(
            html_hdrs.contains("Content-Type: text/html; charset=utf-8\r\n"),
            "{html_hdrs}"
        );
        assert_eq!(html_resp_body, html_body);

        // 2. HEAD request returns headers + Content-Length with empty body.
        let head_resp = send_raw_http(
            addr,
            "HEAD /wasm_web_guest.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        let (head_hdrs, head_body) = split_http_response(&head_resp);
        assert!(head_hdrs.starts_with("HTTP/1.1 200 OK\r\n"), "{head_hdrs}");
        assert!(head_hdrs.contains("Content-Type: application/wasm\r\n"), "{head_hdrs}");
        assert!(
            head_hdrs.contains(&format!("Content-Length: {}\r\n", wasm_body.len())),
            "{head_hdrs}"
        );
        assert!(head_body.is_empty());

        // 3. Traversal returns 404 Not Found with COOP/COEP headers.
        let trav_resp = send_raw_http(
            addr,
            "GET /../Cargo.toml HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        let (trav_hdrs, _) = split_http_response(&trav_resp);
        assert!(trav_hdrs.starts_with("HTTP/1.1 404 Not Found\r\n"), "{trav_hdrs}");
        assert!(
            trav_hdrs.contains("Cross-Origin-Opener-Policy: same-origin\r\n"),
            "{trav_hdrs}"
        );

        // 4. POST returns 405 Method Not Allowed.
        let post_resp = send_raw_http(
            addr,
            "POST /index.html HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n",
        );
        let (post_hdrs, _) = split_http_response(&post_resp);
        assert!(
            post_hdrs.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
            "{post_hdrs}"
        );
        assert!(post_hdrs.contains("Allow: GET, HEAD\r\n"), "{post_hdrs}");

        server_thread.join().expect("join ephemeral server thread");
        let _ = fs::remove_dir_all(&tmp);
    }
}
