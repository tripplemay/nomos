// Nomos Engine v2.0 — Real Chrome & Safari WebGPU <25MB Instant-Play Interactive Runtime
// Strictly Right-Handed (+Y Up, -Z Forward, +X Right), BigInt Micrometer LWC, Zero 2D Fallback.

const MICROMETERS_PER_METER = 1_000_000n;
const CELL_SIZE_UM = 64_000_000n;
const PI_URAD = 3_141_593;
const TAU_URAD = 6_283_185;
const MAX_PITCH_URAD = 1_483_530;
const CHARGING_HANDLE_MAX_UM = 78_000;
const EXPECTED_PARITY_HEX = "46a045403b2a01321a963cdd8059826a5298e790245510e7d40b8f83cdc6c708";
const CLEAR_COLOR = { r: 0.055, g: 0.075, b: 0.125, a: 1.0 };
const NIGHT_CLEAR_COLOR = { r: 0.008, g: 0.014, b: 0.028, a: 1.0 };
const SENTRY_IDS = ["jin_gate_sentry", "watchtower_archer", "jin_courtyard_patrol"];
const MAX_DRAWS = 512;
const MAX_DYNAMIC_VERTICES = 4096;
const MAX_POINT_LIGHTS = 16;
const UNIT_CUBE_VERTS = 36;
const MAT_TACTICAL_CLEAN = 15.0;
const VISION_CONE_SECTORS = 16;
const VISION_CONE_Y_UM = 80_000n;
const OBJECTIVE_POS_UM = [0n, 0n, -18_000_000n];
const CARBINE_5000KM_POS_UM = [5_000_000_000_000n, 1_500_000n, -5_000_000_000_000n];

// ============================================================================
// 1. LWC BigInt Spatial Helpers & Column-Major Right-Handed Matrix Math
// ============================================================================

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function divEuclidBigInt(a, b) {
  const q = a / b;
  const r = a % b;
  return r < 0n ? q - 1n : q;
}

function cellIdFromPosUm(pos) {
  return [
    Number(divEuclidBigInt(pos[0], CELL_SIZE_UM)),
    Number(divEuclidBigInt(pos[1], CELL_SIZE_UM)),
    Number(divEuclidBigInt(pos[2], CELL_SIZE_UM)),
  ];
}

function camRelMeters(posUm, camOriginUm) {
  return [
    Number(posUm[0] - camOriginUm[0]) * 1e-6,
    Number(posUm[1] - camOriginUm[1]) * 1e-6,
    Number(posUm[2] - camOriginUm[2]) * 1e-6,
  ];
}

function translateUm(posUm, dx, dy, dz) {
  return [posUm[0] + BigInt(Math.round(dx)), posUm[1] + BigInt(Math.round(dy)), posUm[2] + BigInt(Math.round(dz))];
}

function offsetAlongDirM(originUm, dir, distM) {
  const scale = distM * 1_000_000;
  return [
    originUm[0] + BigInt(Math.round(dir[0] * scale)),
    originUm[1] + BigInt(Math.round(dir[1] * scale)),
    originUm[2] + BigInt(Math.round(dir[2] * scale)),
  ];
}

function normalizeYawUrad(yaw) {
  let y = Math.trunc(yaw) % TAU_URAD;
  if (y > PI_URAD) y -= TAU_URAD;
  if (y <= -PI_URAD) y += TAU_URAD;
  return y;
}

function normalize3(x, y, z) {
  const len = Math.hypot(x, y, z);
  if (len < 1e-9) return [0, 0, -1];
  const inv = 1 / len;
  return [x * inv, y * inv, z * inv];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Column-major 4x4 Float32Array matching glam::Mat4 & Slang pbr_basic.wgsl verbatim.
function mat4Identity() {
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
  return m;
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[row] * b0 + a[4 + row] * b1 + a[8 + row] * b2 + a[12 + row] * b3;
    }
  }
  return out;
}

function mat4Translation(x, y, z) {
  const m = mat4Identity();
  m[12] = x; m[13] = y; m[14] = z;
  return m;
}

function mat4Scale(sx, sy, sz) {
  const m = new Float32Array(16);
  m[0] = sx; m[5] = sy; m[10] = sz; m[15] = 1;
  return m;
}

// R_y(yaw) * R_x(pitch) * R_z(roll) matching det_rotation_yxz_f32 in camera.rs.
function mat4RotationYxz(yawRad, pitchRad, rollRad) {
  const sy = Math.sin(yawRad), cy = Math.cos(yawRad);
  const sp = Math.sin(pitchRad), cp = Math.cos(pitchRad);
  const sr = Math.sin(rollRad), cr = Math.cos(rollRad);
  const ry = new Float32Array([cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, 0, 1]);
  const rx = new Float32Array([1, 0, 0, 0, 0, cp, sp, 0, 0, -sp, cp, 0, 0, 0, 0, 1]);
  const rz = new Float32Array([cr, sr, 0, 0, -sr, cr, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  return mat4Mul(mat4Mul(ry, rx), rz);
}

// Exact match of nomos_core::WorldPos::camera_relative_transform_f32.
function cameraRelativeTransform(posUm, camOriginUm, yawUrad, pitchUrad) {
  const t = camRelMeters(posUm, camOriginUm);
  const yr = yawUrad * 1e-6;
  const pr = pitchUrad * 1e-6;
  const sy = Math.sin(yr), cy = Math.cos(yr);
  const sp = Math.sin(pr), cp = Math.cos(pr);
  return new Float32Array([
    cy, 0, -sy, 0,
    sy * sp, cp, cy * sp, 0,
    sy * cp, -sp, cy * cp, 0,
    t[0], t[1], t[2], 1,
  ]);
}

// Exact match of nomos_rhi::perspective_rh_zero_to_one (WebGPU 0..1 depth).
function perspectiveRhZeroToOne(fovYRad, aspect, zNear, zFar) {
  const f = 1 / Math.tan(fovYRad * 0.5);
  const nf = 1 / (zNear - zFar);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = zFar * nf;
  m[11] = -1;
  m[14] = zFar * zNear * nf;
  return m;
}

// Exact match of nomos_rhi::look_at_rh_deterministic.
function lookAtRh(eye, target, up) {
  const f = normalize3(target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]);
  const s = normalize3(...cross3(f, up));
  const u = cross3(s, f);
  return new Float32Array([
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1,
  ]);
}

function mulMat4Vec4(m, v) {
  return [
    m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
    m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
    m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
    m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
  ];
}

// Exact 4x4 matrix inverse (column-major) for inverse view_proj 3D-SoM raycasting.
function mat4Invert(m) {
  const inv = new Float32Array(16);
  const m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
  const m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7];
  const m8 = m[8], m9 = m[9], m10 = m[10], m11 = m[11];
  const m12 = m[12], m13 = m[13], m14 = m[14], m15 = m[15];

  inv[0] = m5 * m10 * m15 - m5 * m11 * m14 - m9 * m6 * m15 + m9 * m7 * m14 + m13 * m6 * m11 - m13 * m7 * m10;
  inv[4] = -m4 * m10 * m15 + m4 * m11 * m14 + m8 * m6 * m15 - m8 * m7 * m14 - m12 * m6 * m11 + m12 * m7 * m10;
  inv[8] = m4 * m9 * m15 - m4 * m11 * m13 - m8 * m5 * m15 + m8 * m7 * m13 + m12 * m5 * m11 - m12 * m7 * m9;
  inv[12] = -m4 * m9 * m14 + m4 * m10 * m13 + m8 * m5 * m14 - m8 * m6 * m13 - m12 * m5 * m10 + m12 * m6 * m9;

  inv[1] = -m1 * m10 * m15 + m1 * m11 * m14 + m9 * m2 * m15 - m9 * m3 * m14 - m13 * m2 * m11 + m13 * m3 * m10;
  inv[5] = m0 * m10 * m15 - m0 * m11 * m14 - m8 * m2 * m15 + m8 * m3 * m14 + m12 * m2 * m11 - m12 * m3 * m10;
  inv[9] = -m0 * m9 * m15 + m0 * m11 * m13 + m8 * m1 * m15 - m8 * m3 * m13 - m12 * m1 * m11 + m12 * m3 * m9;
  inv[13] = m0 * m9 * m14 - m0 * m10 * m13 - m8 * m1 * m14 + m8 * m2 * m13 + m12 * m1 * m10 - m12 * m2 * m9;

  inv[2] = m1 * m6 * m15 - m1 * m7 * m14 - m5 * m2 * m15 + m5 * m3 * m14 + m13 * m2 * m7 - m13 * m3 * m6;
  inv[6] = -m0 * m6 * m15 + m0 * m7 * m14 + m4 * m2 * m15 - m4 * m3 * m14 - m12 * m2 * m7 + m12 * m3 * m6;
  inv[10] = m0 * m5 * m15 - m0 * m7 * m13 - m4 * m1 * m15 + m4 * m3 * m13 + m12 * m1 * m7 - m12 * m3 * m5;
  inv[14] = -m0 * m5 * m14 + m0 * m6 * m13 + m4 * m1 * m14 - m4 * m2 * m13 - m12 * m1 * m6 + m12 * m2 * m5;

  inv[3] = -m1 * m6 * m11 + m1 * m7 * m10 + m5 * m2 * m11 - m5 * m3 * m10 - m9 * m2 * m7 + m9 * m3 * m6;
  inv[7] = m0 * m6 * m11 - m0 * m7 * m10 - m4 * m2 * m11 + m4 * m3 * m10 + m8 * m2 * m7 - m8 * m3 * m6;
  inv[11] = -m0 * m5 * m11 + m0 * m7 * m9 + m4 * m1 * m11 - m4 * m3 * m9 - m8 * m1 * m7 + m8 * m3 * m5;
  inv[15] = m0 * m5 * m10 - m0 * m6 * m9 - m4 * m1 * m10 + m4 * m2 * m9 + m8 * m1 * m6 - m8 * m2 * m5;

  const det = m0 * inv[0] + m1 * inv[4] + m2 * inv[8] + m3 * inv[12];
  if (Math.abs(det) < 1e-12) return null;
  const invDet = 1 / det;
  for (let i = 0; i < 16; i++) inv[i] *= invDet;
  return inv;
}

// Gribb-Hartmann frustum plane extraction for WebGPU 0..1 depth column-major viewProj.
function extractFrustumPlanes(vp) {
  const row = (r) => [vp[r], vp[4 + r], vp[8 + r], vp[12 + r]];
  const r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
  const raw = [
    [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]], // Left
    [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]], // Right
    [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]], // Bottom
    [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]], // Top
    [r2[0], r2[1], r2[2], r2[3]],                                 // Near (z >= 0)
    [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]], // Far (z <= w)
  ];
  return raw.map(([a, b, c, d]) => {
    const len = Math.hypot(a, b, c) || 1;
    return [a / len, b / len, c / len, d / len];
  });
}

function sphereInFrustum(planes, cx, cy, cz, radius) {
  for (let i = 0; i < 6; i++) {
    const p = planes[i];
    if (p[0] * cx + p[1] * cy + p[2] * cz + p[3] < -radius) return false;
  }
  return true;
}

// ============================================================================
// 2. Unit Cube Geometry & Distilled Binary Asset Decoders (KTX2, SH, Meshlets)
// ============================================================================

function buildUnitCubeVerticesF32() {
  const out = new Float32Array(UNIT_CUBE_VERTS * 12);
  let ptr = 0;
  const uv = [[0, 1], [1, 1], [1, 0], [0, 0]];
  const pushFace = (p, n) => {
    for (const idx of [0, 1, 2, 0, 2, 3]) {
      out[ptr++] = p[idx][0]; out[ptr++] = p[idx][1]; out[ptr++] = p[idx][2]; out[ptr++] = uv[idx][0];
      out[ptr++] = n[0];      out[ptr++] = n[1];      out[ptr++] = n[2];      out[ptr++] = uv[idx][1];
      out[ptr++] = 1.0;       out[ptr++] = 0.0;       out[ptr++] = 0.0;       out[ptr++] = 1.0;
    }
  };
  pushFace([[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]], [0, 0, 1]);
  pushFace([[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]], [0, 0, -1]);
  pushFace([[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]], [1, 0, 0]);
  pushFace([[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]], [-1, 0, 0]);
  pushFace([[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]], [0, 1, 0]);
  pushFace([[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]], [0, -1, 0]);
  return out;
}

function decodeKtx2Atlas(buf) {
  const u8 = new Uint8Array(buf);
  const magic = [0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A];
  if (u8.byteLength < 104) throw new Error("atlas.ktx2 truncated");
  for (let i = 0; i < 12; i++) {
    if (u8[i] !== magic[i]) throw new Error("atlas.ktx2 invalid Khronos KTX2 identifier");
  }
  const dv = new DataView(buf);
  const width = dv.getUint32(20, true);
  const height = dv.getUint32(24, true);
  const dataOffset = Number(dv.getBigUint64(80, true));
  const dataLen = Number(dv.getBigUint64(88, true));
  const blocksX = Math.ceil(width / 4);
  const blocksY = Math.ceil(height / 4);
  if (dataOffset + dataLen > u8.byteLength || dataLen < blocksX * blocksY * 8) {
    throw new Error("atlas.ktx2 level0 payload out of bounds");
  }
  const rgba = new Uint8Array(width * height * 4);
  let cursor = dataOffset;
  for (let by = 0; by < blocksY; by++) {
    for (let bx = 0; bx < blocksX; bx++) {
      const avgR = u8[cursor];
      const avgG = u8[cursor + 1];
      const avgB = u8[cursor + 2];
      const minLuma = u8[cursor + 3];
      const maxLuma = u8[cursor + 4];
      const alpha = u8[cursor + 5];
      const selector = dv.getUint16(cursor + 6, true);
      cursor += 8;
      const avgLuma = Math.max(1, (avgR * 77 + avgG * 150 + avgB * 29) >> 8);
      for (let py = 0; py < 4; py++) {
        const y = by * 4 + py;
        if (y >= height) continue;
        for (let px = 0; px < 4; px++) {
          const x = bx * 4 + px;
          if (x >= width) continue;
          const hi = (selector & (1 << (py * 4 + px))) !== 0;
          const targetLuma = hi ? maxLuma : minLuma;
          const scale = clamp(targetLuma / avgLuma, 0.62, 1.28);
          const dst = (y * width + x) * 4;
          rgba[dst] = clamp(Math.round(avgR * scale), 0, 255);
          rgba[dst + 1] = clamp(Math.round(avgG * scale), 0, 255);
          rgba[dst + 2] = clamp(Math.round(avgB * scale), 0, 255);
          rgba[dst + 3] = alpha;
        }
      }
    }
  }
  return { width, height, rgba };
}

function decodeProbesShBin(buf) {
  const u8 = new Uint8Array(buf);
  const magic = String.fromCharCode(...u8.subarray(0, 8));
  if (u8.byteLength < 24 || magic !== "NOMS_SH1") {
    throw new Error(`probes.sh.bin invalid magic: ${magic}`);
  }
  const dv = new DataView(buf);
  const version = dv.getUint32(8, true);
  const cellSizeM = dv.getFloat32(12, true);
  const probeCount = dv.getUint32(20, true);
  let sumR = 0, sumG = 0, sumB = 0;
  let cursor = 24;
  for (let i = 0; i < probeCount && cursor + 124 <= u8.byteLength; i++) {
    // Skip 3*i32 coord + u32 sample_count = 16B; read L0 DC RGB (first 3 floats of 9x3 coeffs)
    sumR += Math.max(0, dv.getFloat32(cursor + 16, true));
    sumG += Math.max(0, dv.getFloat32(cursor + 20, true));
    sumB += Math.max(0, dv.getFloat32(cursor + 24, true));
    cursor += 124;
  }
  const denom = Math.max(1, probeCount);
  const dcAvg = [(sumR / denom) * 0.886, (sumG / denom) * 0.886, (sumB / denom) * 0.886];
  const luma = clamp(dcAvg[0] * 0.3 + dcAvg[1] * 0.59 + dcAvg[2] * 0.11, 0.65, 1.35);
  return { version, cellSizeM, probeCount, ambientGain: luma };
}

function decodeMeshletsBin(buf) {
  const u8 = new Uint8Array(buf);
  const magic = String.fromCharCode(...u8.subarray(0, 8));
  if (u8.byteLength < 56 || magic !== "NOMS_ML1") {
    throw new Error(`meshlets.bin invalid magic: ${magic}`);
  }
  const dv = new DataView(buf);
  const version = dv.getUint32(8, true);
  const posCount = dv.getUint32(12, true);
  const meshletCount = dv.getUint32(16, true);
  const totalTriangles = dv.getUint32(20, true);
  let cursor = 56 + posCount * 12;
  const spheres = [];
  for (let i = 0; i < meshletCount && cursor + 52 <= u8.byteLength; i++) {
    const id = dv.getUint32(cursor, true);
    const vCount = dv.getUint32(cursor + 4, true);
    const tCount = dv.getUint32(cursor + 8, true);
    // cursor+12..20 = u64 lock_border_mask
    const cx = dv.getFloat32(cursor + 20, true);
    const cy = dv.getFloat32(cursor + 24, true);
    const cz = dv.getFloat32(cursor + 28, true);
    const radius = dv.getFloat32(cursor + 32, true);
    // cursor+36..52 = normal cone (4*f32)
    spheres.push({ id, cx, cy, cz, radius });
    cursor += 52 + vCount * 4 + tCount * 3;
  }
  return { version, posCount, meshletCount, totalTriangles, spheres };
}

// ============================================================================
// 3. Universal 4-Rig Camera Controller (Exact Port of camera.rs)
// ============================================================================

function computeBasis(yawUrad, pitchUrad) {
  const yr = yawUrad * 1e-6;
  const pr = pitchUrad * 1e-6;
  const sy = Math.sin(yr), cy = Math.cos(yr);
  const sp = Math.sin(pr), cp = Math.cos(pr);
  return {
    right: [cy, 0, -sy],
    up: [sy * sp, cp, cy * sp],
    forward: [-sy * cp, sp, -cy * cp],
  };
}

class QingheCamera {
  constructor() {
    this.rig = 1; // 1=Tactical, 2=OTS, 3=FPS, 4=FreeFlight
    this.yawUrad = 660_000;
    this.pitchUrad = 520_000;
    this.tacticalBoomUm = 28_000_000;
    this.otsArmUm = 4_800_000;
    this.freeEyeUm = [15_000_000n, 14_000_000n, 9_000_000n];
    this.freeYawUrad = 660_000;
    this.freePitchUrad = -480_000;
    this.fovY = 0.85;
  }

  activeYawUrad() {
    return this.rig === 4 ? this.freeYawUrad : this.yawUrad;
  }

  switchRig(nextRig, scoutPosUm, scoutYawUrad, crouched) {
    const r = clamp(Math.trunc(nextRig), 1, 4);
    if (this.rig === r) return;
    const prev = this.resolveView(scoutPosUm, crouched);
    if (r === 1) {
      this.yawUrad = 660_000;
      this.pitchUrad = 520_000;
      this.tacticalBoomUm = 28_000_000;
    } else if (r === 2) {
      this.yawUrad = scoutYawUrad;
      this.pitchUrad = -180_000;
      this.otsArmUm = 4_800_000;
    } else if (r === 3) {
      this.yawUrad = scoutYawUrad;
      this.pitchUrad = -60_000;
    } else {
      const d = camRelMeters(prev.target, prev.origin);
      const horiz = Math.max(1e-6, Math.hypot(d[0], d[2]));
      this.freeEyeUm = [...prev.origin];
      this.freeYawUrad = normalizeYawUrad(Math.round(Math.atan2(-d[0], -d[2]) * 1e6));
      this.freePitchUrad = clamp(Math.round(Math.atan2(d[1], horiz) * 1e6), -1_350_000, 1_350_000);
    }
    this.rig = r;
  }

  orbit(dyawUrad, dpitchUrad) {
    if (this.rig === 1) {
      this.yawUrad = normalizeYawUrad(this.yawUrad + dyawUrad);
      this.pitchUrad = clamp(this.pitchUrad + dpitchUrad, 260_000, 1_390_000);
    } else if (this.rig === 2 || this.rig === 3) {
      this.yawUrad = normalizeYawUrad(this.yawUrad + dyawUrad);
      this.pitchUrad = clamp(this.pitchUrad + dpitchUrad, -950_000, 850_000);
    } else {
      this.freeYawUrad = normalizeYawUrad(this.freeYawUrad + dyawUrad);
      this.freePitchUrad = clamp(this.freePitchUrad + dpitchUrad, -MAX_PITCH_URAD + 50_000, MAX_PITCH_URAD - 50_000);
    }
  }

  zoom(steps) {
    if (this.rig === 1) {
      this.tacticalBoomUm = clamp(this.tacticalBoomUm - Math.round(steps * 1_600_000), 10_000_000, 48_000_000);
    } else if (this.rig === 2) {
      this.otsArmUm = clamp(this.otsArmUm - Math.round(steps * 450_000), 2_000_000, 11_000_000);
    } else if (this.rig === 3) {
      this.fovY = clamp(this.fovY - steps * 0.04, 0.45, 1.15);
    } else {
      const b = computeBasis(this.freeYawUrad, this.freePitchUrad);
      this.freeEyeUm = offsetAlongDirM(this.freeEyeUm, b.forward, steps * 1.2);
    }
  }

  stepFreeFlight(rightInput, upInput, fwdInput, dtS) {
    if (this.rig !== 4) return;
    const speed = 10.0 * dtS;
    const b = computeBasis(this.freeYawUrad, this.freePitchUrad);
    const dx = (b.right[0] * rightInput + b.forward[0] * fwdInput) * speed;
    const dy = (b.right[1] * rightInput + b.forward[1] * fwdInput + upInput) * speed;
    const dz = (b.right[2] * rightInput + b.forward[2] * fwdInput) * speed;
    this.freeEyeUm = translateUm(this.freeEyeUm, dx * 1e6, dy * 1e6, dz * 1e6);
  }

  movePermille(rightInput, fwdInput) {
    if (rightInput === 0 && fwdInput === 0) return [0, 0];
    const yr = this.activeYawUrad() * 1e-6;
    const sy = Math.sin(yr), cy = Math.cos(yr);
    let wx = fwdInput * (-sy) + rightInput * cy;
    let wz = fwdInput * (-cy) + rightInput * (-sy);
    const mag = Math.hypot(wx, wz);
    if (mag > 1) { wx /= mag; wz /= mag; }
    return [
      clamp(Math.round(wx * 1000), -1000, 1000),
      clamp(Math.round(wz * 1000), -1000, 1000),
    ];
  }

  resolveView(scoutPosUm, crouched) {
    if (this.rig === 1) {
      const px = (scoutPosUm[0] * 45n) / 100n;
      let pz = (scoutPosUm[2] * 45n - 1_000_000_000n) / 100n;
      if (pz < -16_000_000n) pz = -16_000_000n;
      if (pz > -4_000_000n) pz = -4_000_000n;
      const pivot = [px, 1_500_000n, pz];
      const elev = clamp(Math.abs(this.pitchUrad), 0, MAX_PITCH_URAD);
      const b = computeBasis(this.yawUrad, -elev);
      const eye = translateUm(
        pivot,
        -b.forward[0] * this.tacticalBoomUm,
        -b.forward[1] * this.tacticalBoomUm,
        -b.forward[2] * this.tacticalBoomUm
      );
      return { origin: eye, target: pivot, fovY: this.fovY, zNear: 0.2, zFar: 200.0 };
    }
    if (this.rig === 2) {
      const eyeH = crouched ? 1_100_000n : 1_600_000n;
      const pivot = [scoutPosUm[0], scoutPosUm[1] + eyeH, scoutPosUm[2]];
      const b = computeBasis(this.yawUrad, this.pitchUrad);
      const eye = translateUm(
        pivot,
        b.right[0] * 850_000 - b.forward[0] * this.otsArmUm,
        b.right[1] * 850_000 - b.forward[1] * this.otsArmUm,
        b.right[2] * 850_000 - b.forward[2] * this.otsArmUm
      );
      return { origin: eye, target: offsetAlongDirM(eye, b.forward, 14.0), fovY: this.fovY, zNear: 0.2, zFar: 200.0 };
    }
    if (this.rig === 3) {
      const eyeH = crouched ? 1_020_000n : 1_620_000n;
      const base = [scoutPosUm[0], scoutPosUm[1] + eyeH, scoutPosUm[2]];
      const b = computeBasis(this.yawUrad, this.pitchUrad);
      const origin = offsetAlongDirM(base, b.forward, 0.45);
      return { origin, target: offsetAlongDirM(origin, b.forward, 14.0), fovY: this.fovY, zNear: 0.2, zFar: 200.0 };
    }
    const b = computeBasis(this.freeYawUrad, this.freePitchUrad);
    return { origin: this.freeEyeUm, target: offsetAlongDirM(this.freeEyeUm, b.forward, 14.0), fovY: this.fovY, zNear: 0.2, zFar: 200.0 };
  }
}

// ============================================================================
// 4. Material Classification & 3D-SoM Yaw-Rotated World AABB Raycast
// ============================================================================

function classifyEntityMaterial(ent) {
  const uri = ent.prefab || "";
  const isLit = Boolean(ent.lit || ent.torch_lit);
  if (uri.includes("oil_lantern")) {
    return isLit
      ? [[1.8, 1.15, 0.35, 1.0], [0.05, 0.25, 0.0, 5.0]]
      : [[0.16, 0.14, 0.12, 1.0], [0.6, 0.55, 0.0, 5.0]];
  }
  if (uri.includes("gatehouse")) return [[0.46, 0.33, 0.23, 1.0], [0.0, 0.80, 0.85, 1.0]];
  if (uri.includes("watchtower")) {
    const w = isLit ? 1.15 : 0.85;
    return [[0.52 * w, 0.38 * w, 0.24 * w, 1.0], [0.05, 0.72, 0.85, 2.0]];
  }
  if (uri.includes("wall")) return [[0.58, 0.54, 0.46, 1.0], [0.0, 0.92, 0.75, 3.0]];
  if (uri.includes("supply_crate")) return [[0.66, 0.48, 0.26, 1.0], [0.0, 0.78, 0.65, 4.0]];
  if (uri.includes("jin_heavy_sentry")) return [[0.74, 0.22, 0.18, 1.0], [0.45, 0.42, 0.15, 6.0]];
  if (uri.includes("operative_scout")) return [[0.18, 0.62, 0.56, 1.0], [0.25, 0.48, 0.10, 7.0]];
  return [[0.62, 0.62, 0.62, 1.0], [0.1, 0.6, 0.5, 0.0]];
}

function isEntityHiddenByCutaway(ent, cutawayActive, prefabMeshes = null) {
  if (!cutawayActive) return false;
  // Hide elevated upper-story actors/props sitting on sliced upper stories (e.g. watchtower archer 6.5m, watchtower lantern 3.45m).
  if (ent.worldPosUm && ent.worldPosUm[1] >= 2_700_000n) return true;
  const subs = prefabMeshes && ent.prefab ? prefabMeshes[ent.prefab] : null;
  if (subs && subs.some((s) => !s.cutaway_roof) && subs.some((s) => s.cutaway_roof)) {
    return false; // Keep lower story submeshes; skip only s.cutaway_roof submeshes.
  }
  const bminY = ent.bounds_um ? ent.bounds_um.min_um[1] : 0;
  const bmaxY = ent.bounds_um ? ent.bounds_um.max_um[1] : 0;
  // Never hide ground-anchored multi-story buildings (e.g. relay_gatehouse 0..6m); slice them to 2.6m instead!
  if (bminY < 2_550_000 && bmaxY > 2_800_000 && !(ent.id || "").toLowerCase().includes("roof")) {
    return false;
  }
  return (ent.cutaway_layer || 0) > 0 || (ent.id || "").toLowerCase().includes("roof");
}

function entityWorldAabbUm(ent, cutawayActive) {
  const bmin = ent.bounds_um.min_um;
  const bmax = ent.bounds_um.max_um;
  const yr = (ent.yaw_micro_rad || 0) * 1e-6;
  const sy = Math.sin(yr), cy = Math.cos(yr);
  const corners = [
    [bmin[0], bmin[2]],
    [bmax[0], bmin[2]],
    [bmax[0], bmax[2]],
    [bmin[0], bmax[2]],
  ];
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const [lx, lz] of corners) {
    const rx = lx * cy + lz * sy;
    const rz = -lx * sy + lz * cy;
    if (rx < minX) minX = rx;
    if (rx > maxX) maxX = rx;
    if (rz < minZ) minZ = rz;
    if (rz > maxZ) maxZ = rz;
  }
  const minY = bmin[1];
  let maxY = bmax[1];
  if (cutawayActive && maxY > 2_800_000 && minY < 2_550_000) {
    maxY = 2_600_000;
  }
  const wp = ent.worldPosUm;
  return {
    minUm: [wp[0] + BigInt(Math.round(minX)), wp[1] + BigInt(Math.round(minY)), wp[2] + BigInt(Math.round(minZ))],
    maxUm: [wp[0] + BigInt(Math.round(maxX)), wp[1] + BigInt(Math.round(maxY)), wp[2] + BigInt(Math.round(maxZ))],
  };
}

function intersectRayAabbSlab(rayDir, aabbMin, aabbMax) {
  let tNear = 0.0;
  let tFar = Infinity;
  for (let axis = 0; axis < 3; axis++) {
    const d = rayDir[axis];
    if (Math.abs(d) < 1e-9) {
      if (0 < aabbMin[axis] || 0 > aabbMax[axis]) return null;
    } else {
      const invD = 1 / d;
      let t0 = aabbMin[axis] * invD;
      let t1 = aabbMax[axis] * invD;
      if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
      if (t0 > tNear) tNear = t0;
      if (t1 < tFar) tFar = t1;
      if (tFar < tNear) return null;
    }
  }
  return tFar >= 0 && Number.isFinite(tNear) ? tNear : null;
}

// ============================================================================
// 5. Real WebGPU PBR Engine & Main Runtime Controller
// ============================================================================

async function loadWasmGuest(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch WASM guest ${url}: HTTP ${resp.status}`);
  if (typeof WebAssembly.instantiateStreaming === "function") {
    try {
      const { instance } = await WebAssembly.instantiateStreaming(resp.clone(), {});
      return instance.exports;
    } catch (_) {
      // Fallback when server lacks application/wasm MIME or Safari streaming edge case.
    }
  }
  const bytes = await resp.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  return instance.exports;
}

class NomosWebGpuRuntime {
  constructor() {
    this.canvas = document.getElementById("nomos-canvas");
    this.dom = {
      badgeMode: document.getElementById("badge-mode"),
      valTick: document.getElementById("val-tick"),
      valFps: document.getElementById("val-fps"),
      badgeGpu: document.getElementById("badge-gpu"),
      rigGroup: document.getElementById("rig-group"),
      rigBtns: Array.from(document.querySelectorAll("[data-rig]")),
      clusterQinghe: document.getElementById("cluster-qinghe"),
      clusterFps: document.getElementById("cluster-fps"),
      valAmmo: document.getElementById("val-ammo"),
      valStance: document.getElementById("val-stance"),
      badgeAlert: document.getElementById("badge-alert"),
      valObj: document.getElementById("val-obj"),
      btnCutaway: document.getElementById("btn-cutaway"),
      valBolt: document.getElementById("val-bolt"),
      valLwcErr: document.getElementById("val-lwc-err"),
      btnBoltPull: document.getElementById("btn-bolt-pull"),
      btnBoltRel: document.getElementById("btn-bolt-rel"),
      btnMode: document.getElementById("btn-mode"),
      btnParity: document.getElementById("btn-parity"),
      badgeParity: document.getElementById("badge-parity"),
      badgeBundle: document.getElementById("badge-bundle"),
      somPanel: document.getElementById("som-panel"),
      somMeta: document.getElementById("som-meta"),
      somJson: document.getElementById("som-json"),
      somActions: document.getElementById("som-actions"),
      btnResume: document.getElementById("btn-resume"),
      btnCopyAnchor: document.getElementById("btn-copy-anchor"),
      btnDlAnchor: document.getElementById("btn-dl-anchor"),
      btnClearAnchor: document.getElementById("btn-clear-anchor"),
      toast: document.getElementById("toast"),
      crosshair: document.getElementById("crosshair"),
      valWorld: document.getElementById("val-world"),
      valCell: document.getElementById("val-cell"),
      valBlake3: document.getElementById("val-blake3"),
      valAssets: document.getElementById("val-assets"),
      valLegend: document.getElementById("val-legend"),
      gpuFallback: document.getElementById("gpu-fallback"),
      fallbackReason: document.getElementById("fallback-reason"),
    };

    // GPU handles
    this.device = null;
    this.ctx = null;
    this.format = "";
    this.adapterName = "unavailable";
    this.webgpuActive = false;
    this.pipeline = null;
    this.bindGroup = null;
    this.frameBuf = null;
    this.drawBuf = null;
    this.vertexBuf = null;
    this.depthTex = null;
    this.depthView = null;
    this.depthW = 0;
    this.depthH = 0;
    this.drawStride = 256;
    this.frameStaging = new Float32Array(172); // 688 bytes
    this.frameStagingU32 = new Uint32Array(this.frameStaging.buffer);
    this.drawStaging = null;
    this.customVertsStaging = new Float32Array(MAX_DYNAMIC_VERTICES * 12);
    this.drawQueue = [];
    this.customVertCursor = 0;
    this.prefabMeshes = {};
    this.staticVertCount = 0;
    this.dynamicVertBase = UNIT_CUBE_VERTS;
    this.materialLayers = 1;
    this.pointLights = [];

    // Distilled assets & WASM
    this.manifest = null;
    this.sceneData = null;
    this.baseEntities = [];
    this.liveEntities = [];
    this.anchorOriginUm = [0n, 0n, 0n];
    this.probesInfo = { probeCount: 0, ambientGain: 1.0 };
    this.meshletsInfo = { meshletCount: 0, spheres: [] };
    this.visibleMeshlets = 0;
    this.bundleBytes = 0;
    this.wasm = null;
    this.wasmLoaded = false;
    this.hasM01 = false;
    this.hasFps = false;
    this.hasParity = false;

    // Live simulation & UI state
    this.ready = false;
    this.mode = "qinghe"; // "qinghe" | "fps"
    this.camera = new QingheCamera();
    this.paused = false;
    this.cutawayActive = false;
    this.selectedEntity = null;
    this.activeTracer = null;

    // Qinghe snapshot synced from WASM
    this.tick = 0;
    this.scoutPosUm = [0n, 0n, 0n];
    this.scoutYawUrad = 0;
    this.ammo = 30;
    this.ammoMax = 30;
    this.crouched = false;
    this.objectiveComplete = false;
    this.alertState = "UNAWARE";
    this.sentries = [];
    this.simBlake3 = "0".repeat(64);
    this.parityHex = null;
    this.parityMatched = false;

    // Pending edge-triggered action bits
    this.pendingCrouch = false;
    this.pendingFire = false;
    this.pendingTakedown = false;
    this.pendingInteract = false;

    // 5,000 km FPS Rifle Inspection state
    this.fpsTick = 0;
    this.fpsBoltUm = 0;
    this.fpsTargetBoltUm = 0;
    this.fpsMagTilted = false;
    this.fpsOrbitYawUrad = 820_000;
    this.fpsOrbitPitchUrad = 310_000;
    this.fpsInspectDistUm = 250_000;
    this.fpsTelemetry = {
      boltMm: 0,
      cameraRelErrMm: 0,
      naiveF32ErrMm: 209.0,
      boltDepthCm: 25.0,
      cellId: [78125, 0, -78125],
    };

    // Current frame projection cache (for exact inverse view_proj raycast)
    this.lastViewProj = mat4Identity();
    this.lastCamView = { origin: [0n, 0n, 0n], target: [0n, 0n, -10_000_000n], fovY: 0.85, zNear: 0.2, zFar: 200.0 };

    // Input & frame timing
    this.keys = new Set();
    this.dragging = false;
    this.dragMoved = 0;
    this.lastMouseX = 0;
    this.lastMouseY = 0;
    this.frameCount = 0;
    this.fps = 60;
    this._fpsWindowStart = performance.now();
    this._fpsFrames = 0;
    this._lastRafTs = performance.now();
    this._simAccum = 0;
    this._toastTimer = null;
  }

  showFallback(reason) {
    this.dom.fallbackReason.textContent = String(reason);
    this.dom.gpuFallback.classList.remove("hidden");
    this.dom.badgeGpu.textContent = "WebGPU unavailable";
    this.dom.badgeGpu.className = "pill pill-crimson";
  }

  showToast(msg, ms = 2400) {
    this.dom.toast.textContent = msg;
    this.dom.toast.classList.remove("hidden");
    if (this._toastTimer) clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => this.dom.toast.classList.add("hidden"), ms);
  }

  async init() {
    this.bindEvents();
    this.exposeVerificationApi();

    if (!navigator.gpu) {
      this.showFallback("navigator.gpu is not defined in this browser.");
      return;
    }

    let adapter = null;
    try {
      adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) adapter = await navigator.gpu.requestAdapter();
    } catch (err) {
      this.showFallback(`WebGPU requestAdapter failed: ${err}`);
      return;
    }
    if (!adapter) {
      this.showFallback("No compatible WebGPU GPU adapter found.");
      return;
    }

    // Safari 18+ & Chrome 113+ safe adapter info extraction.
    try {
      const info = adapter.info || (typeof adapter.requestAdapterInfo === "function" ? await adapter.requestAdapterInfo() : null);
      if (info) {
        this.adapterName = info.description || info.device || info.architecture || info.vendor || "WebGPU Adapter";
      } else {
        this.adapterName = "WebGPU Adapter";
      }
    } catch (_) {
      this.adapterName = "WebGPU Adapter";
    }

    try {
      this.device = await adapter.requestDevice();
    } catch (err) {
      this.showFallback(`WebGPU requestDevice failed: ${err}`);
      return;
    }

    this.device.lost.then((info) => {
      this.webgpuActive = false;
      this.showToast(`WebGPU device lost: ${info.message || info.reason}`, 5000);
    });

    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx = this.canvas.getContext("webgpu");
    if (!this.ctx) {
      this.showFallback("canvas.getContext('webgpu') returned null.");
      return;
    }
    this.ctx.configure({ device: this.device, format: this.format, alphaMode: "opaque" });

    // Parallel load of all distilled bundle assets.
    const [manifestText, sceneJson, wgslCode, probesBuf, meshletsBuf, atlasBuf] = await Promise.all([
      fetch("./manifest.json").then((r) => r.text()),
      fetch("./scene.json").then((r) => r.json()),
      fetch("./pbr_basic.wgsl").then((r) => r.text()),
      fetch("./probes.sh.bin").then((r) => r.arrayBuffer()),
      fetch("./meshlets.bin").then((r) => r.arrayBuffer()),
      fetch("./atlas.ktx2").then((r) => r.arrayBuffer()),
    ]);

    const manifest = JSON.parse(manifestText);
    this.manifest = manifest;
    this.sceneData = sceneJson;
    this.bundleBytes = (manifest.files || []).reduce((acc, f) => acc + (f.bytes || 0), 0)
      + new TextEncoder().encode(manifestText).byteLength;
    this.probesInfo = decodeProbesShBin(probesBuf);
    this.meshletsInfo = decodeMeshletsBin(meshletsBuf);
    const atlas = decodeKtx2Atlas(atlasBuf);

    // Optional Phase B distilled .glb vertex pack + 16-layer 256px OpenPBR texture strips.
    const hasFile = (name) => (manifest.files || []).some((f) => f.file === name);
    let meshesBuf = null;
    if (hasFile("meshes.json") && hasFile("meshes.bin")) {
      const [meshesJson, rawMeshes] = await Promise.all([
        fetch("./meshes.json").then((r) => r.json()),
        fetch("./meshes.bin").then((r) => r.arrayBuffer()),
      ]);
      this.prefabMeshes = meshesJson.prefabs || {};
      this.staticVertCount = meshesJson.total_static_vertices || 0;
      this.dynamicVertBase = UNIT_CUBE_VERTS + this.staticVertCount;
      meshesBuf = rawMeshes;
    }

    let materialBank = null;
    if (hasFile("materials.json") && hasFile("materials_albedo.png") && hasFile("materials_normal.png") && hasFile("materials_orm.png")) {
      const [matsMeta, albBlob, nrmBlob, ormBlob] = await Promise.all([
        fetch("./materials.json").then((r) => r.json()),
        fetch("./materials_albedo.png").then((r) => r.blob()),
        fetch("./materials_normal.png").then((r) => r.blob()),
        fetch("./materials_orm.png").then((r) => r.blob()),
      ]);
      const sz = matsMeta.size | 0;
      const layers = matsMeta.layers | 0;
      const stripH = sz * layers;
      const decodeStrip = async (blob) => {
        const bitmap = await createImageBitmap(blob, {
          premultiplyAlpha: "none",
          colorSpaceConversion: "none",
        });
        const c = document.createElement("canvas");
        c.width = sz;
        c.height = stripH;
        const g = c.getContext("2d", { willReadFrequently: true });
        g.drawImage(bitmap, 0, 0, sz, stripH);
        const raw = g.getImageData(0, 0, sz, stripH).data;
        if (typeof bitmap.close === "function") bitmap.close();
        return new Uint8Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
      };
      const [albedoRgba, normalRgba, ormRgba] = await Promise.all([
        decodeStrip(albBlob),
        decodeStrip(nrmBlob),
        decodeStrip(ormBlob),
      ]);
      materialBank = { size: sz, layers, albedoRgba, normalRgba, ormRgba };
    }

    const ac = sceneJson.anchor_cell || [0, 0, 0];
    this.anchorOriginUm = [
      BigInt(ac[0]) * CELL_SIZE_UM,
      BigInt(ac[1]) * CELL_SIZE_UM,
      BigInt(ac[2]) * CELL_SIZE_UM,
    ];
    this.baseEntities = (sceneJson.entities || []).map((e) => ({
      ...e,
      worldPosUm: e.world_pos_um.map((v) => BigInt(v)),
    }));
    this.liveEntities = this.baseEntities.map((e) => ({ ...e, worldPosUm: [...e.worldPosUm], bounds_um: { min_um: [...e.bounds_um.min_um], max_um: [...e.bounds_um.max_um] } }));

    // Load optional Rust WASM32 guest module (zero host imports {}).
    if (manifest.wasm_guest) {
      try {
        this.wasm = await loadWasmGuest("./" + manifest.wasm_guest);
        this.wasmLoaded = true;
        this.hasM01 = typeof this.wasm.nomos_m01_init === "function" && typeof this.wasm.nomos_m01_step === "function";
        this.hasFps = typeof this.wasm.nomos_fps_init === "function" && typeof this.wasm.nomos_fps_step === "function";
        this.hasParity = typeof this.wasm.nomos_parity_run === "function" && typeof this.wasm.nomos_parity_digest_byte === "function";
        if (this.hasM01) {
          this.wasm.nomos_m01_init();
          this.syncFromM01Wasm();
        }
        if (this.hasFps) {
          this.wasm.nomos_fps_init();
          this.stepFpsWasm();
        }
      } catch (err) {
        this.showToast(`WASM load warning: ${err}`, 4000);
      }
    }

    await this.initGpuPipeline(wgslCode, atlas, meshesBuf, materialBank);
    this.resizeCanvas();
    this.webgpuActive = true;

    // Render initial frame immediately so ready state reflects live WebGPU pixels.
    this.renderFrame();
    this.updateHud();
    this.ready = true;

    this._lastRafTs = performance.now();
    requestAnimationFrame((ts) => this.loop(ts));
  }

  async initGpuPipeline(wgslCode, atlas, meshesBuf = null, materialBank = null) {
    const device = this.device;
    this.drawStride = Math.max(256, device.limits.minUniformBufferOffsetAlignment || 256);
    this.drawStaging = new Float32Array((MAX_DRAWS * this.drawStride) / 4);

    const shaderModule = device.createShaderModule({ label: "nomos_pbr_basic_wgsl", code: wgslCode });
    if (typeof shaderModule.getCompilationInfo === "function") {
      const info = await shaderModule.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === "error");
      for (const msg of errs) console.error("[WGSL ERROR]", msg.message);
      if (errs.length > 0) {
        throw new Error(`WGSL compilation failed: ${errs[0].message}`);
      }
    }

    const bgl = device.createBindGroupLayout({
      label: "nomos_pbr_bgl",
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", minBindingSize: 688 } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 96 } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
      ],
    });

    const pipelineLayout = device.createPipelineLayout({ label: "nomos_pbr_pl", bindGroupLayouts: [bgl] });
    this.pipeline = device.createRenderPipeline({
      label: "nomos_pbr_pipeline",
      layout: pipelineLayout,
      vertex: { module: shaderModule, entryPoint: "vs_main" },
      primitive: { topology: "triangle-list", frontFace: "ccw", cullMode: "back" },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
      fragment: {
        module: shaderModule,
        entryPoint: "fs_main",
        targets: [{ format: this.format }],
      },
    });

    this.frameBuf = device.createBuffer({
      label: "g_frame",
      size: 704,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.drawBuf = device.createBuffer({
      label: "g_draw_dynamic",
      size: MAX_DRAWS * this.drawStride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.vertexBuf = device.createBuffer({
      label: "g_vertices",
      size: (this.dynamicVertBase + MAX_DYNAMIC_VERTICES) * 48,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.vertexBuf, 0, buildUnitCubeVerticesF32());
    if (meshesBuf && meshesBuf.byteLength > 0) {
      device.queue.writeBuffer(this.vertexBuf, UNIT_CUBE_VERTS * 48, meshesBuf);
    }

    const downsampleMip = (srcRgba, srcW, srcH, isNormal) => {
      const nextW = Math.max(1, srcW >> 1);
      const nextH = Math.max(1, srcH >> 1);
      const dst = new Uint8Array(nextW * nextH * 4);
      for (let y = 0; y < nextH; y++) {
        const sy0 = Math.min(y * 2, srcH - 1);
        const sy1 = Math.min(y * 2 + 1, srcH - 1);
        for (let x = 0; x < nextW; x++) {
          const sx0 = Math.min(x * 2, srcW - 1);
          const sx1 = Math.min(x * 2 + 1, srcW - 1);
          const i00 = (sy0 * srcW + sx0) * 4;
          const i10 = (sy0 * srcW + sx1) * 4;
          const i01 = (sy1 * srcW + sx0) * 4;
          const i11 = (sy1 * srcW + sx1) * 4;
          const out = (y * nextW + x) * 4;
          if (isNormal) {
            const nx = ((srcRgba[i00] + srcRgba[i10] + srcRgba[i01] + srcRgba[i11]) * 0.25) / 127.5 - 1.0;
            const ny = ((srcRgba[i00 + 1] + srcRgba[i10 + 1] + srcRgba[i01 + 1] + srcRgba[i11 + 1]) * 0.25) / 127.5 - 1.0;
            const nz = ((srcRgba[i00 + 2] + srcRgba[i10 + 2] + srcRgba[i01 + 2] + srcRgba[i11 + 2]) * 0.25) / 127.5 - 1.0;
            const inv = 1.0 / Math.max(Math.hypot(nx, ny, nz), 1e-6);
            dst[out] = clamp(Math.round((nx * inv * 0.5 + 0.5) * 255), 0, 255);
            dst[out + 1] = clamp(Math.round((ny * inv * 0.5 + 0.5) * 255), 0, 255);
            dst[out + 2] = clamp(Math.round((nz * inv * 0.5 + 0.5) * 255), 0, 255);
            dst[out + 3] = 255;
          } else {
            for (let c = 0; c < 4; c++) {
              dst[out + c] = (srcRgba[i00 + c] + srcRgba[i10 + c] + srcRgba[i01 + c] + srcRgba[i11 + c] + 2) >> 2;
            }
          }
        }
      }
      return { w: nextW, h: nextH, rgba: dst };
    };

    let albedoTex, normalTex, ormTex;
    if (materialBank && materialBank.layers > 0 && materialBank.size > 0) {
      const { size, layers, albedoRgba, normalRgba, ormRgba } = materialBank;
      const mipCount = Math.floor(Math.log2(Math.max(size, 1))) + 1;
      const uploadStrip = (label, stripData, isNormal) => {
        const tex = device.createTexture({
          label,
          size: { width: size, height: size, depthOrArrayLayers: layers },
          mipLevelCount: mipCount,
          format: "rgba8unorm",
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        const layerBytes = size * size * 4;
        for (let layer = 0; layer < layers; layer++) {
          let curW = size;
          let curH = size;
          let curRgba = stripData.subarray(layer * layerBytes, (layer + 1) * layerBytes);
          for (let mip = 0; mip < mipCount; mip++) {
            device.queue.writeTexture(
              { texture: tex, mipLevel: mip, origin: { x: 0, y: 0, z: layer } },
              curRgba,
              { bytesPerRow: curW * 4, rowsPerImage: curH },
              { width: curW, height: curH, depthOrArrayLayers: 1 }
            );
            if (mip + 1 < mipCount) {
              const next = downsampleMip(curRgba, curW, curH, isNormal);
              curW = next.w;
              curH = next.h;
              curRgba = next.rgba;
            }
          }
        }
        return tex;
      };
      albedoTex = uploadStrip("g_albedo_array_16", albedoRgba, false);
      normalTex = uploadStrip("g_normal_array_16", normalRgba, true);
      ormTex = uploadStrip("g_orm_array_16", ormRgba, false);
      this.materialLayers = layers;
    } else {
      const mipLevelCount = Math.floor(Math.log2(Math.max(atlas.width, atlas.height, 1))) + 1;
      albedoTex = device.createTexture({
        label: "g_albedo_array_ktx2",
        size: { width: atlas.width, height: atlas.height, depthOrArrayLayers: 1 },
        mipLevelCount,
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      let curW = atlas.width;
      let curH = atlas.height;
      let curRgba = atlas.rgba;
      for (let mip = 0; mip < mipLevelCount; mip++) {
        device.queue.writeTexture(
          { texture: albedoTex, mipLevel: mip },
          curRgba,
          { bytesPerRow: curW * 4, rowsPerImage: curH },
          { width: curW, height: curH, depthOrArrayLayers: 1 }
        );
        if (mip + 1 < mipLevelCount) {
          const next = downsampleMip(curRgba, curW, curH, false);
          curW = next.w;
          curH = next.h;
          curRgba = next.rgba;
        }
      }
      const makeFlat1x1 = (label, rgba) => {
        const t = device.createTexture({
          label,
          size: { width: 1, height: 1, depthOrArrayLayers: 1 },
          format: "rgba8unorm",
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        device.queue.writeTexture(
          { texture: t },
          new Uint8Array(rgba),
          { bytesPerRow: 4, rowsPerImage: 1 },
          { width: 1, height: 1, depthOrArrayLayers: 1 }
        );
        return t;
      };
      normalTex = makeFlat1x1("g_normal_array_flat", [128, 128, 255, 255]);
      ormTex = makeFlat1x1("g_orm_array_neutral", [255, 175, 0, 0]);
      this.materialLayers = 1;
    }
    const linearSampler = device.createSampler({
      label: "g_linear_sampler",
      magFilter: "linear",
      minFilter: "linear",
      mipmapFilter: "linear",
      maxAnisotropy: 16,
      addressModeU: "repeat",
      addressModeV: "repeat",
    });

    this.bindGroup = device.createBindGroup({
      label: "nomos_pbr_bg",
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.frameBuf, offset: 0, size: 688 } },
        { binding: 1, resource: { buffer: this.drawBuf, offset: 0, size: 96 } },
        { binding: 2, resource: { buffer: this.vertexBuf } },
        { binding: 3, resource: albedoTex.createView({ dimension: "2d-array" }) },
        { binding: 4, resource: linearSampler },
        { binding: 5, resource: normalTex.createView({ dimension: "2d-array" }) },
        { binding: 6, resource: ormTex.createView({ dimension: "2d-array" }) },
      ],
    });
  }

  resizeCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = Math.max(1, Math.floor(this.canvas.clientWidth || window.innerWidth || 1280));
    const cssH = Math.max(1, Math.floor(this.canvas.clientHeight || window.innerHeight || 720));
    const w = Math.max(1, Math.floor(cssW * dpr));
    const h = Math.max(1, Math.floor(cssH * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    if (this.device && (this.depthW !== w || this.depthH !== h)) {
      if (this.depthTex) this.depthTex.destroy();
      this.depthTex = this.device.createTexture({
        label: "nomos_depth32f",
        size: { width: w, height: h, depthOrArrayLayers: 1 },
        format: "depth32float",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.depthView = this.depthTex.createView();
      this.depthW = w;
      this.depthH = h;
    }
  }

  // ==========================================================================
  // 6. WASM Authoritative Simulation Sync (20 Hz Mission 01 + 5,000 km FPS)
  // ==========================================================================

  readBlake3Hex(fn) {
    let hex = "";
    for (let i = 0; i < 32; i++) {
      hex += (fn(i) & 0xff).toString(16).padStart(2, "0");
    }
    return hex;
  }

  syncFromM01Wasm() {
    if (!this.hasM01) return;
    const w = this.wasm;
    this.tick = Number(w.nomos_m01_tick());
    this.scoutPosUm = [
      BigInt(w.nomos_m01_scout_pos_um(0)),
      BigInt(w.nomos_m01_scout_pos_um(1)),
      BigInt(w.nomos_m01_scout_pos_um(2)),
    ];
    this.scoutYawUrad = w.nomos_m01_scout_yaw_urad() | 0;
    const flags = w.nomos_m01_scout_flags() >>> 0;
    this.crouched = (flags & 1) !== 0;
    this.objectiveComplete = (flags & 2) !== 0;
    const alertCode = (flags >>> 2) & 0x3;
    this.alertState = alertCode === 0 ? "UNAWARE" : alertCode === 1 ? "SUSPICIOUS" : "ALARMED";
    this.ammo = w.nomos_m01_ammo_current() >>> 0;
    this.ammoMax = w.nomos_m01_ammo_max() >>> 0;

    const sentryCount = w.nomos_m01_sentry_count() >>> 0;
    this.sentries = [];
    for (let i = 0; i < sentryCount; i++) {
      const st = w.nomos_m01_sentry_state(i) >>> 0;
      this.sentries.push({
        idx: i,
        id: SENTRY_IDS[i] || `jin_sentry_${i}`,
        posUm: [
          BigInt(w.nomos_m01_sentry_pos_um(i, 0)),
          BigInt(w.nomos_m01_sentry_pos_um(i, 1)),
          BigInt(w.nomos_m01_sentry_pos_um(i, 2)),
        ],
        yawUrad: w.nomos_m01_sentry_yaw_urad(i) | 0,
        alive: (st & 1) !== 0,
        alertCode: (st >>> 1) & 0x3,
        alertnessPermille: (st >>> 16) & 0xffff,
        visionRangeUm: BigInt(w.nomos_m01_sentry_vision_range_um(i)),
        halfFovUrad: w.nomos_m01_sentry_vision_half_fov_urad(i) | 0,
      });
    }
    if (typeof w.nomos_m01_sim_blake3_byte === "function") {
      this.simBlake3 = this.readBlake3Hex((i) => w.nomos_m01_sim_blake3_byte(i));
    }

    // Mirror live scout & sentries into liveEntities (matches QingheMode::sync_live_lockfile).
    const next = this.baseEntities.map((e) => ({
      ...e,
      worldPosUm: [...e.worldPosUm],
      bounds_um: { min_um: [...e.bounds_um.min_um], max_um: [...e.bounds_um.max_um] },
    }));
    const scoutRec = next.find((e) => e.id === "vanguard_scout");
    if (scoutRec) {
      scoutRec.worldPosUm = [...this.scoutPosUm];
      scoutRec.yaw_micro_rad = this.scoutYawUrad;
      scoutRec.bounds_um.max_um[1] = this.crouched ? 1_100_000 : 1_800_000;
    }
    for (const s of this.sentries) {
      const hUm = s.alive ? 1_800_000 : 320_000;
      const existing = next.find((e) => e.id === s.id);
      if (existing) {
        existing.worldPosUm = [...s.posUm];
        existing.yaw_micro_rad = s.yawUrad;
        existing.bounds_um.max_um[1] = hUm;
      } else {
        next.push({
          id: s.id,
          prefab: "cas://qinghe_1122/jin_heavy_sentry_v1",
          worldPosUm: [...s.posUm],
          yaw_micro_rad: s.yawUrad,
          bounds_um: { min_um: [-350_000, 0, -350_000], max_um: [350_000, hUm, 350_000] },
          cutaway_layer: 0,
          lit: false,
          torch_lit: false,
        });
      }
    }
    this.liveEntities = next;
  }

  stepFpsWasm() {
    this.fpsTick += 1;
    const diff = this.fpsTargetBoltUm - this.fpsBoltUm;
    const stepMax = 13_000;
    if (Math.abs(diff) <= stepMax) this.fpsBoltUm = this.fpsTargetBoltUm;
    else this.fpsBoltUm += diff > 0 ? stepMax : -stepMax;

    if (this.hasFps) {
      this.wasm.nomos_fps_step(this.fpsBoltUm | 0, this.fpsOrbitYawUrad | 0);
      const errNm = this.wasm.nomos_fps_camera_rel_error_nm() >>> 0;
      const naiveUm = this.wasm.nomos_fps_naive_f32_error_um() >>> 0;
      const depthUm = this.wasm.nomos_fps_bolt_depth_um() | 0;
      this.fpsTelemetry = {
        boltMm: this.fpsBoltUm / 1000,
        cameraRelErrMm: errNm / 1_000_000,
        naiveF32ErrMm: naiveUm / 1000,
        boltDepthCm: depthUm / 10_000,
        cellId: cellIdFromPosUm(CARBINE_5000KM_POS_UM),
      };
    } else {
      this.fpsTelemetry = {
        boltMm: this.fpsBoltUm / 1000,
        cameraRelErrMm: 0.0,
        naiveF32ErrMm: 209.0,
        boltDepthCm: this.fpsInspectDistUm / 10_000,
        cellId: cellIdFromPosUm(CARBINE_5000KM_POS_UM),
      };
    }
  }

  stepSimulationTick() {
    if (this.paused) return;

    // Continuous keyboard camera orbit (Arrows)
    const yawStep = 65_000;
    const pitchStep = 45_000;
    let dYaw = 0, dPitch = 0;
    if (this.keys.has("ArrowLeft")) dYaw += yawStep;
    if (this.keys.has("ArrowRight")) dYaw -= yawStep;
    if (this.keys.has("ArrowUp")) dPitch += pitchStep;
    if (this.keys.has("ArrowDown")) dPitch -= pitchStep;
    if (dYaw !== 0 || dPitch !== 0) {
      if (this.mode === "qinghe") this.camera.orbit(dYaw, dPitch);
      else this.orbitFps(dYaw, dPitch);
    }

    if (this.mode === "fps") {
      this.stepFpsWasm();
      return;
    }

    const fwd = (this.keys.has("KeyW") ? 1 : 0) - (this.keys.has("KeyS") ? 1 : 0);
    const right = (this.keys.has("KeyD") ? 1 : 0) - (this.keys.has("KeyA") ? 1 : 0);
    if (this.camera.rig === 4) {
      const up = (this.keys.has("KeyE") ? 1 : 0) - (this.keys.has("KeyQ") ? 1 : 0);
      this.camera.stepFreeFlight(right, up, fwd, 0.05);
    }

    let mask = 0;
    if (this.pendingCrouch) { mask |= 1 << 0; this.pendingCrouch = false; }
    if (this.pendingFire) { mask |= 1 << 1; this.pendingFire = false; }
    if (this.pendingTakedown) { mask |= 1 << 2; this.pendingTakedown = false; }
    if (this.pendingInteract) { mask |= 1 << 3; this.pendingInteract = false; }

    const [mx, mz] = this.camera.rig === 4 ? [0, 0] : this.camera.movePermille(right, fwd);
    const ammoBefore = this.ammo;
    if (this.hasM01) {
      this.wasm.nomos_m01_step(mx, mz, 0, mask >>> 0);
      this.syncFromM01Wasm();
    } else {
      this.tick += 1;
    }

    if (this.ammo < ammoBefore) {
      const muzzleY = this.crouched ? 880_000n : 1_320_000n;
      const start = [this.scoutPosUm[0], this.scoutPosUm[1] + muzzleY, this.scoutPosUm[2]];
      const hitDist = this.clipRayUm(this.scoutPosUm[0], this.scoutPosUm[2], this.scoutYawUrad, 24_000_000n);
      const yr = this.scoutYawUrad * 1e-6;
      const end = [
        start[0] + BigInt(Math.round(-Math.sin(yr) * Number(hitDist))),
        start[1],
        start[2] + BigInt(Math.round(-Math.cos(yr) * Number(hitDist))),
      ];
      this.activeTracer = { start, end, frames: 16 };
      this.showToast(`SUPPRESSED SHOT (${this.ammo}/${this.ammoMax})`, 1400);
    }
  }

  clipRayUm(oxUm, ozUm, yawUrad, maxRangeUm) {
    if (this.hasM01 && typeof this.wasm.nomos_m01_ray_clip_range_um === "function") {
      return BigInt(this.wasm.nomos_m01_ray_clip_range_um(BigInt(oxUm), BigInt(ozUm), yawUrad | 0, BigInt(maxRangeUm)));
    }
    return BigInt(maxRangeUm);
  }

  orbitFps(dyawUrad, dpitchUrad) {
    this.fpsOrbitYawUrad = normalizeYawUrad(this.fpsOrbitYawUrad + dyawUrad);
    this.fpsOrbitPitchUrad = clamp(this.fpsOrbitPitchUrad + dpitchUrad, -850_000, 950_000);
  }

  // ==========================================================================
  // 7. Draw Queue Staging & Scene Assembly (Qinghe M01 + 5,000km FPS Carbine)
  // ==========================================================================

  beginFrameDraws() {
    this.drawQueue.length = 0;
    this.customVertCursor = 0;
    this.pointLights.length = 0;
  }

  pushPointLight(worldPosUm, camOriginUm, radiusM, colorRgb, intensity) {
    if (this.pointLights.length >= MAX_POINT_LIGHTS || radiusM <= 0.05 || intensity <= 0.0) return;
    const rel = camRelMeters(worldPosUm, camOriginUm);
    this.pointLights.push({
      posRadius: [rel[0], rel[1], rel[2], radiusM],
      colorIntensity: [colorRgb[0], colorRgb[1], colorRgb[2], intensity],
    });
  }

  localToWorldPosUm(originUm, yawUrad, ox, oy, oz) {
    const yr = yawUrad * 1e-6;
    const s = Math.sin(yr), c = Math.cos(yr);
    const wx = ox * c + oz * s;
    const wz = -ox * s + oz * c;
    return [
      originUm[0] + BigInt(Math.round(wx * 1_000_000)),
      originUm[1] + BigInt(Math.round(oy * 1_000_000)),
      originUm[2] + BigInt(Math.round(wz * 1_000_000)),
    ];
  }

  pushDraw(model, baseColor, mrMat, vertexStart = 0, vertexCount = UNIT_CUBE_VERTS) {
    const slot = this.drawQueue.length;
    if (slot >= MAX_DRAWS) return;
    const base = (slot * this.drawStride) / 4;
    this.drawStaging.set(model, base);
    this.drawStaging[base + 16] = baseColor[0];
    this.drawStaging[base + 17] = baseColor[1];
    this.drawStaging[base + 18] = baseColor[2];
    this.drawStaging[base + 19] = baseColor[3];
    this.drawStaging[base + 20] = mrMat[0];
    this.drawStaging[base + 21] = mrMat[1];
    this.drawStaging[base + 22] = mrMat[2];
    this.drawStaging[base + 23] = mrMat[3];
    this.drawQueue.push({ slot, vertexStart, vertexCount });
  }

  pushWorldBox(camOriginUm, worldPosUm, yawUrad, sx, sy, sz, cx, cy, cz, color, mr) {
    const tf = cameraRelativeTransform(worldPosUm, camOriginUm, yawUrad, 0);
    const model = mat4Mul(mat4Mul(tf, mat4Translation(cx, cy, cz)), mat4Scale(sx, sy, sz));
    this.pushDraw(model, color, mr);
  }

  pushCustomUpTri(a, b, c) {
    if (this.customVertCursor + 3 > MAX_DYNAMIC_VERTICES) return;
    const nx = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]);
    const ny = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
    void nx;
    const v1 = ny >= 0 ? b : c;
    const v2 = ny >= 0 ? c : b;
    const verts = [[a, 0.5, 0.5], [v1, 1.0, 0.0], [v2, 0.0, 1.0]];
    let ptr = this.customVertCursor * 12;
    for (const [p, u, v] of verts) {
      this.customVertsStaging[ptr++] = p[0];
      this.customVertsStaging[ptr++] = p[1];
      this.customVertsStaging[ptr++] = p[2];
      this.customVertsStaging[ptr++] = u;
      this.customVertsStaging[ptr++] = 0;
      this.customVertsStaging[ptr++] = 1;
      this.customVertsStaging[ptr++] = 0;
      this.customVertsStaging[ptr++] = v;
      this.customVertsStaging[ptr++] = 1;
      this.customVertsStaging[ptr++] = 0;
      this.customVertsStaging[ptr++] = 0;
      this.customVertsStaging[ptr++] = 1;
    }
    this.customVertCursor += 3;
  }

  pushEdgeRibbon(p0, p1, halfW) {
    const dx = p1[0] - p0[0], dz = p1[2] - p0[2];
    const len = Math.hypot(dx, dz);
    if (len < 1e-4) return;
    const px = (-dz / len) * halfW;
    const pz = (dx / len) * halfW;
    const a = [p0[0] - px, p0[1] + 0.015, p0[2] - pz];
    const b = [p0[0] + px, p0[1] + 0.015, p0[2] + pz];
    const c = [p1[0] + px, p1[1] + 0.015, p1[2] + pz];
    const d = [p1[0] - px, p1[1] + 0.015, p1[2] - pz];
    this.pushCustomUpTri(a, b, c);
    this.pushCustomUpTri(a, c, d);
  }

  buildQingheDraws(cam) {
    const useNightBank = this.materialLayers >= 16;
    const tacticalMatId = useNightBank ? MAT_TACTICAL_CLEAN : 9.0;
    const flicker = 0.90 + 0.10 * Math.sin(this.frameCount * 0.21 + 0.7);
    const lanternCol = [1.0, 0.50, 0.14];

    // 1. Ground plane (42 x 0.2 x 42 m wet blue flagstones in Phase B night mode)
    if (useNightBank) {
      this.pushWorldBox(cam.origin, [0n, -100_000n, -10_000_000n], 0, 42, 0.2, 42, 0, 0, 0, [0.92, 0.95, 1.0, 1.0], [0.02, 0.42, -0.92, 0.0]);
    } else {
      this.pushWorldBox(cam.origin, [0n, -100_000n, -10_000_000n], 0, 42, 0.2, 42, 0, 0, 0, [0.24, 0.25, 0.23, 1.0], [0.0, 0.95, 0.55, 0.0]);
    }
    const diamondRot = cameraRelativeTransform([0n, 0n, 0n], [0n, 0n, 0n], 785_398, 615_480);
    const selId = this.selectedEntity ? this.selectedEntity.id : null;

    // 2. Scene entities (Phase B .glb multi-material submeshes + smart cutaway + gold 3D-SoM selection)
    for (const ent of this.liveEntities) {
      if (isEntityHiddenByCutaway(ent, this.cutawayActive, this.prefabMeshes)) continue;
      const bmin = ent.bounds_um.min_um;
      const bmax = ent.bounds_um.max_um;
      const sx = Math.max(bmax[0] - bmin[0], 100_000) * 1e-6;
      const sz = Math.max(bmax[2] - bmin[2], 100_000) * 1e-6;
      let sy = Math.max(bmax[1] - bmin[1], 100_000) * 1e-6;
      const minY = bmin[1] * 1e-6;
      const maxY = bmax[1] * 1e-6;
      const cx = (bmin[0] + bmax[0]) * 0.5e-6;
      let cy = (bmin[1] + bmax[1]) * 0.5e-6;
      const cz = (bmin[2] + bmax[2]) * 0.5e-6;

      const sliced = this.cutawayActive && bmax[1] > 2_800_000 && minY < 2.55;
      const effectiveMaxY = sliced ? 2.6 : maxY;
      if (sliced) {
        sy = Math.max(2.6 - minY, 0.1);
        cy = (minY + 2.6) * 0.5;
      }

      const uri = ent.prefab || "";
      const subs = this.prefabMeshes[uri] || null;
      const hasGlb = Boolean(subs && subs.length > 0);
      const isDownedSentry = uri.includes("sentry") && bmax[1] <= 500_000;
      const isCrouchedScout = uri.includes("scout") && bmax[1] < 1_500_000;
      const isSelected = selId === ent.id;

      let baseTf;
      if (hasGlb && isDownedSentry) {
        baseTf = mat4Mul(cameraRelativeTransform(ent.worldPosUm, cam.origin, ent.yaw_micro_rad || 0, 1_570_796), mat4Translation(0, 0.22, 0));
      } else if (hasGlb && isCrouchedScout) {
        baseTf = mat4Mul(cameraRelativeTransform(ent.worldPosUm, cam.origin, ent.yaw_micro_rad || 0, 0), mat4Scale(1.02, 0.68, 1.02));
      } else if (hasGlb && uri === "cas://qinghe_1122/song_relay_gatehouse_v1" && sx < 9.5) {
        baseTf = mat4Mul(cameraRelativeTransform(ent.worldPosUm, cam.origin, ent.yaw_micro_rad || 0, 0), mat4Scale(clamp(sx / 10.0, 0.75, 1.0), clamp(sy / 6.0, 0.85, 1.0), 1.0));
      } else {
        baseTf = cameraRelativeTransform(ent.worldPosUm, cam.origin, ent.yaw_micro_rad || 0, 0);
      }

      if (hasGlb) {
        for (const sm of subs) {
          if (this.cutawayActive && sm.cutaway_roof) continue;
          let bc = sm.base_color;
          let mr = [sm.metallic, sm.roughness, sm.tex_weight, sm.material_id];
          if (isSelected) {
            bc = [1.65, 1.30, 0.28, 1.0];
            mr = [0.25, 0.28, 0.0, tacticalMatId];
          } else if (isDownedSentry) {
            bc = [Math.min(bc[0], 0.45), Math.min(bc[1], 0.45), Math.min(bc[2], 0.45), bc[3]];
          }
          this.pushDraw(baseTf, bc, mr, sm.vertex_start, sm.vertex_count);
        }
      } else {
        const model = mat4Mul(mat4Mul(baseTf, mat4Translation(cx, cy, cz)), mat4Scale(sx, sy, sz));
        let [baseColor, mr] = classifyEntityMaterial(ent);
        if (isSelected) {
          baseColor = [1.65, 1.30, 0.28, 1.0];
          mr = [0.25, 0.28, 0.10, mr[3]];
        }
        this.pushDraw(model, baseColor, mr);
      }

      if (sliced && !hasGlb) {
        const rim = mat4Mul(mat4Mul(baseTf, mat4Translation(cx, effectiveMaxY + 0.04, cz)), mat4Scale(sx + 0.06, 0.08, sz + 0.06));
        this.pushDraw(rim, [0.96, 0.62, 0.24, 1.0], [0.05, 0.45, 0.0, tacticalMatId]);
      }
      if (isSelected) {
        const marker = mat4Mul(mat4Mul(mat4Mul(baseTf, mat4Translation(cx, effectiveMaxY + 0.85, cz)), diamondRot), mat4Scale(0.65, 0.65, 0.65));
        this.pushDraw(marker, [2.10, 1.65, 0.32, 1.0], [0.15, 0.22, 0.0, tacticalMatId]);
      }

      // Dynamic 2400K architectural point lights (matching qinghe_mode.rs).
      if (useNightBank) {
        if (uri.includes("gatehouse") || uri.includes("granary_hall")) {
          for (const lx of [-2.8, 2.8]) {
            const lpos = this.localToWorldPosUm(ent.worldPosUm, ent.yaw_micro_rad || 0, lx, 2.45, -sz * 0.5 - 0.42);
            this.pushPointLight(lpos, cam.origin, 13.5, lanternCol, 16.5 * flicker);
          }
        } else if (uri.includes("watchtower") && ent.torch_lit && !this.cutawayActive) {
          const bpos = this.localToWorldPosUm(ent.worldPosUm, ent.yaw_micro_rad || 0, -sx * 0.35, sy + 0.45, 0.0);
          this.pushPointLight(bpos, cam.origin, 14.5, lanternCol, 18.0 * flicker);
        } else if (uri.includes("oil_lantern") && ent.lit && !(this.cutawayActive && ent.worldPosUm[1] >= 2_700_000n)) {
          const glowPulse = 0.85 + 0.15 * Math.sin(this.frameCount * 0.18);
          this.pushPointLight(ent.worldPosUm, cam.origin, 13.0, lanternCol, 15.5 * glowPulse);
        }
      }
    }

    // 3. Scout visor + suppressed rifle silhouette (whitebox fallback only when .glb absent)
    if (!this.prefabMeshes["cas://qinghe_1122/operative_scout_v1"]) {
      const rifleY = this.crouched ? 0.78 : 1.24;
      this.pushWorldBox(cam.origin, this.scoutPosUm, this.scoutYawUrad, 0.10, 0.10, 0.85, 0.22, rifleY, -0.45, [0.24, 0.88, 0.84, 1.0], [0.65, 0.30, 0.0, 7.0]);
    }

    // 4. Wall-clipped 3D sentry vision cones (non-occluding tactical grid + outer rim, hidden for elevated archers during cutaway)
    const identity = mat4Identity();
    const hasSentryGlb = Boolean(this.prefabMeshes["cas://qinghe_1122/jin_heavy_sentry_v1"]);
    for (const s of this.sentries) {
      if (!s.alive) continue;
      if (this.cutawayActive && s.posUm[1] >= 2_700_000n) continue;
      const fill = s.alertCode === 0 ? [0.14, 0.68, 0.34, 1.0] : s.alertCode === 1 ? [0.95, 0.62, 0.10, 1.0] : [0.95, 0.18, 0.14, 1.0];
      const edge = s.alertCode === 0 ? [0.28, 1.38, 0.66, 1.0] : s.alertCode === 1 ? [1.78, 1.16, 0.24, 1.0] : [2.15, 0.36, 0.28, 1.0];
      const coneY = VISION_CONE_Y_UM + BigInt(s.idx) * 18_000n + (s.alertCode === 1 ? 60_000n : s.alertCode === 2 ? 120_000n : 0n);
      const originRel = camRelMeters([s.posUm[0], coneY, s.posUm[2]], cam.origin);
      const endpoints = [];
      for (let i = 0; i <= VISION_CONE_SECTORS; i++) {
        const frac = i / VISION_CONE_SECTORS;
        const offset = Math.round((-1 + 2 * frac) * s.halfFovUrad);
        const rayYaw = s.yawUrad + offset;
        const clippedUm = this.clipRayUm(s.posUm[0], s.posUm[2], rayYaw, s.visionRangeUm);
        const yr = rayYaw * 1e-6;
        const endWorld = [
          s.posUm[0] + BigInt(Math.round(-Math.sin(yr) * Number(clippedUm))),
          coneY,
          s.posUm[2] + BigInt(Math.round(-Math.cos(yr) * Number(clippedUm))),
        ];
        endpoints.push(camRelMeters(endWorld, cam.origin));
      }

      if (useNightBank) {
        const gridStart = this.dynamicVertBase + this.customVertCursor;
        for (const sc of [0.38, 0.72]) {
          for (let i = 0; i < VISION_CONE_SECTORS; i++) {
            const p0 = [
              originRel[0] + (endpoints[i][0] - originRel[0]) * sc,
              originRel[1] + (endpoints[i][1] - originRel[1]) * sc,
              originRel[2] + (endpoints[i][2] - originRel[2]) * sc,
            ];
            const p1 = [
              originRel[0] + (endpoints[i + 1][0] - originRel[0]) * sc,
              originRel[1] + (endpoints[i + 1][1] - originRel[1]) * sc,
              originRel[2] + (endpoints[i + 1][2] - originRel[2]) * sc,
            ];
            this.pushEdgeRibbon(p0, p1, 0.035);
          }
        }
        for (const spoke of [VISION_CONE_SECTORS >> 2, VISION_CONE_SECTORS >> 1, (VISION_CONE_SECTORS * 3) >> 2]) {
          if (endpoints[spoke]) this.pushEdgeRibbon(originRel, endpoints[spoke], 0.035);
        }
        const gridCount = this.dynamicVertBase + this.customVertCursor - gridStart;
        if (gridCount > 0) this.pushDraw(identity, fill, [0.0, 0.62, 0.0, tacticalMatId], gridStart, gridCount);
      } else {
        const fanStart = this.dynamicVertBase + this.customVertCursor;
        for (let i = 0; i < VISION_CONE_SECTORS; i++) {
          this.pushCustomUpTri(originRel, endpoints[i], endpoints[i + 1]);
        }
        const fanCount = this.dynamicVertBase + this.customVertCursor - fanStart;
        if (fanCount > 0) this.pushDraw(identity, fill, [0.0, 0.78, 0.0, 11.0], fanStart, fanCount);
      }

      const rimStart = this.dynamicVertBase + this.customVertCursor;
      for (let i = 0; i < VISION_CONE_SECTORS; i++) this.pushEdgeRibbon(endpoints[i], endpoints[i + 1], 0.08);
      this.pushEdgeRibbon(originRel, endpoints[0], 0.08);
      this.pushEdgeRibbon(originRel, endpoints[endpoints.length - 1], 0.08);
      const rimCount = this.dynamicVertBase + this.customVertCursor - rimStart;
      if (rimCount > 0) this.pushDraw(identity, edge, [0.0, 0.35, 0.0, useNightBank ? tacticalMatId : 12.0], rimStart, rimCount);

      if (!hasSentryGlb) {
        this.pushWorldBox(cam.origin, s.posUm, s.yawUrad, 0.18, 0.18, 0.36, 0.0, 1.35, -0.35, edge, [0.2, 0.4, 0.0, 6.0]);
      }
      if (useNightBank) {
        const handLight = this.localToWorldPosUm(s.posUm, s.yawUrad, 0.0, 1.45, -0.55);
        this.pushPointLight(handLight, cam.origin, 7.5, lanternCol, 7.2 * flicker);
      }
    }

    // 5. Pulsing objective beacon at relay_gatehouse (0, 0, -18 m)
    const pulse = 0.5 + 0.5 * Math.sin(this.frameCount * 0.11 + this.tick * 0.25);
    const pillarCol = this.objectiveComplete
      ? [1.65, 1.45, 0.32, 1.0]
      : [0.14 + pulse * 0.12, 1.05 + pulse * 0.55, 0.92 + pulse * 0.48, 1.0];
    const pillarH = 1.95 + pulse * 0.25;
    const pillarR = 0.11 + pulse * 0.03;
    const beaconMat = useNightBank ? tacticalMatId : 13.0;
    this.pushWorldBox(cam.origin, OBJECTIVE_POS_UM, 0, pillarR, pillarH, pillarR, 0, pillarH * 0.5, 0, pillarCol, [0.05, 0.25, 0.0, beaconMat]);
    if (useNightBank) {
      const objLight = this.localToWorldPosUm(OBJECTIVE_POS_UM, 0, 0.0, 1.8, 0.0);
      this.pushPointLight(objLight, cam.origin, 5.0, this.objectiveComplete ? [1.0, 0.85, 0.28] : [0.18, 0.92, 0.86], 1.8);
    }
    for (const [ox, oz, sx, sz] of [[0, -1.2, 2.4, 0.12], [0, 1.2, 2.4, 0.12], [-1.2, 0, 0.12, 2.4], [1.2, 0, 0.12, 2.4]]) {
      this.pushWorldBox(cam.origin, OBJECTIVE_POS_UM, 0, sx, 0.06, sz, ox, 0.05, oz, pillarCol, [0.05, 0.35, 0.0, beaconMat]);
    }

    // 6. Active suppressed rifle tracer beam
    if (this.activeTracer) {
      const tr = this.activeTracer;
      const d = camRelMeters(tr.end, tr.start);
      const len = Math.hypot(d[0], d[1], d[2]);
      if (len > 0.2) {
        const mid = [
          (tr.start[0] + tr.end[0]) / 2n,
          (tr.start[1] + tr.end[1]) / 2n,
          (tr.start[2] + tr.end[2]) / 2n,
        ];
        const yaw = Math.round(Math.atan2(-d[0], -d[2]) * 1e6);
        this.pushWorldBox(cam.origin, mid, yaw, 0.07, 0.07, len, 0, 0, 0, [2.40, 2.10, 0.65, 1.0], [0.0, 0.2, 0.0, useNightBank ? tacticalMatId : 14.0]);
      }
      if (tr.frames > 1) tr.frames -= 1;
      else this.activeTracer = null;
    }

    // 7. Pure-presentation M01 courtyard dressing & outer horizon earth skirt (Phase B/VS-2 parity).
    if (useNightBank) {
      this.pushWorldBox(cam.origin, [0n, -240_000n, -10_000_000n], 0, 150, 0.2, 150, 0, 0, 0, [0.24, 0.26, 0.28, 1.0], [0.0, 0.94, -0.92, 3.0]);
      for (const [cx, cz, sx, sz] of [[0, -31, 42.4, 0.45], [0, 11, 42.4, 0.45], [-21, -10, 0.45, 42.4], [21, -10, 0.45, 42.4]]) {
        this.pushWorldBox(cam.origin, [BigInt(Math.round(cx * 1e6)), 10_000n, BigInt(Math.round(cz * 1e6))], 0, sx, 0.16, sz, 0, 0, 0, [0.82, 0.84, 0.86, 1.0], [0.0, 0.82, -0.90, 9.0]);
      }
      const props = [
        ["cas://qinghe_1122/song_stone_steps_v1", 0.0, -17.35, 3_141_593, 1.0],
        ["cas://qinghe_1122/song_wine_jar_cluster_v1", -4.45, -16.95, 250_000, 1.0],
        ["cas://qinghe_1122/song_grain_sack_stack_v1", 4.35, -16.85, -350_000, 1.0],
        ["cas://qinghe_1122/song_banner_pole_v1", -5.95, -17.40, 180_000, 1.0],
        ["cas://qinghe_1122/song_banner_pole_v1", 7.85, -14.80, -240_000, 1.0],
        ["cas://qinghe_1122/song_wooden_cart_v1", -10.8, -8.5, 420_000, 1.0],
        ["cas://qinghe_1122/song_hitching_post_v1", -10.4, -16.2, 0, 1.0],
        ["cas://qinghe_1122/song_stone_lantern_v1", -2.9, -1.6, 200_000, 1.0],
        ["cas://qinghe_1122/song_barricade_chevaux_v1", -12.6, -2.5, 650_000, 1.0],
        ["cas://qinghe_1122/song_barricade_chevaux_v1", 12.2, -3.2, -550_000, 1.0],
        ["cas://qinghe_1122/song_pine_tree_v1", -14.5, -22.5, 400_000, 1.08],
        ["cas://qinghe_1122/song_pine_tree_v1", -14.2, -10.5, 1_900_000, 0.96],
        ["cas://qinghe_1122/song_pine_tree_v1", 14.2, -21.8, -1_200_000, 1.12],
        ["cas://qinghe_1122/song_pine_tree_v1", 14.8, -7.2, 2_400_000, 1.02],
        ["cas://qinghe_1122/song_pine_tree_v1", -8.5, -26.5, 800_000, 1.25],
        ["cas://qinghe_1122/song_pine_tree_v1", 8.2, -26.0, -700_000, 1.22],
        ["cas://qinghe_1122/song_pine_tree_v1", 1.2, -28.2, 1_450_000, 1.32],
        ["cas://qinghe_1122/song_bamboo_clump_v1", -11.4, -14.2, 300_000, 1.0],
        ["cas://qinghe_1122/song_bamboo_clump_v1", 12.6, -16.8, -1_100_000, 1.05],
        ["cas://qinghe_1122/song_bamboo_clump_v1", -12.8, 2.5, 950_000, 0.92],
        ["cas://qinghe_1122/song_bamboo_clump_v1", 10.6, 2.8, -450_000, 0.95],
        ["cas://qinghe_1122/song_moss_rock_v1", -13.2, -21.5, 500_000, 1.0],
        ["cas://qinghe_1122/song_moss_rock_v1", 13.4, -20.5, -800_000, 1.15],
        ["cas://qinghe_1122/song_moss_rock_v1", -12.0, -6.5, 1_250_000, 0.9],
        ["cas://qinghe_1122/song_moss_rock_v1", 12.8, -8.0, -350_000, 1.05],
      ];
      for (const [uri, wx, wz, yaw, sc] of props) {
        const subs = this.prefabMeshes[uri];
        if (!subs) continue;
        const wp = [BigInt(Math.round(wx * 1e6)), 0n, BigInt(Math.round(wz * 1e6))];
        const model = mat4Mul(cameraRelativeTransform(wp, cam.origin, yaw, 0), mat4Scale(sc, sc, sc));
        for (const sm of subs) {
          this.pushDraw(model, sm.base_color, [sm.metallic, sm.roughness, sm.tex_weight, sm.material_id], sm.vertex_start, sm.vertex_count);
        }
      }
      this.pushPointLight([-2_900_000n, 1_320_000n, -1_600_000n], cam.origin, 7.6, [1.0, 0.54, 0.16], 6.4 * flicker);
    }
  }

  resolveFpsCamera() {
    const target = [CARBINE_5000KM_POS_UM[0] + 30_000n, CARBINE_5000KM_POS_UM[1] + 18_000n, CARBINE_5000KM_POS_UM[2]];
    const yr = this.fpsOrbitYawUrad * 1e-6;
    const pr = this.fpsOrbitPitchUrad * 1e-6;
    const sy = Math.sin(yr), cy = Math.cos(yr);
    const sp = Math.sin(pr), cp = Math.cos(pr);
    const dist = this.fpsInspectDistUm;
    const eye = translateUm(target, sy * cp * dist, sp * dist, cy * cp * dist);
    return { origin: eye, target, fovY: 0.96, zNear: 0.03, zFar: 30.0 };
  }

  buildFpsCarbineDraws(cam) {
    // Exact 5,000 km LWC camera-relative articulated carbine (matches fps_mode.rs verbatim!).
    const rootTf = cameraRelativeTransform(CARBINE_5000KM_POS_UM, cam.origin, 1_570_796, 0);
    const id = mat4Identity();
    const pushPart = (pos, rot, sc, col, mr) => {
      const m = mat4Mul(mat4Mul(mat4Mul(rootTf, mat4Translation(pos[0], pos[1], pos[2])), rot), mat4Scale(sc[0], sc[1], sc[2]));
      this.pushDraw(m, col, mr);
    };

    const gunmetal = [0.22, 0.25, 0.29, 1.0];
    const charcoal = [0.14, 0.16, 0.19, 1.0];
    const steel = [0.68, 0.72, 0.78, 1.0];
    const brass = [1.15, 0.86, 0.34, 1.0];
    const fdeTan = [0.56, 0.48, 0.36, 1.0];
    const amberLatch = [1.45, 0.88, 0.20, 1.0];
    const pullM = this.fpsBoltUm * 1e-6;

    // 1. Upper & lower receivers + dual ejection ports & sliding brass/steel bolt carrier
    pushPart([0, 0.028, 0.015], id, [0.044, 0.048, 0.215], gunmetal, [0.85, 0.28, 0, 1]);
    pushPart([0, -0.018, 0.025], id, [0.042, 0.044, 0.195], charcoal, [0.75, 0.36, 0, 1]);
    for (const sx of [-0.022, 0.022]) {
      pushPart([sx, 0.026, -0.015], id, [0.008, 0.022, 0.092], [0.04, 0.04, 0.05, 1.0], [0.2, 0.8, 0, 1]);
      pushPart([sx * 0.92, 0.026, -0.015 + pullM * 0.75], id, [0.012, 0.018, 0.084], pullM > 0.01 ? brass : steel, [0.92, 0.20, 0, 2]);
    }
    // 2. Tan quad-rail handguard + 8 Picatinny top rail ribs
    pushPart([0, 0.024, -0.220], id, [0.048, 0.052, 0.250], fdeTan, [0.35, 0.55, 0.15, 3]);
    for (let i = 0; i < 8; i++) {
      pushPart([0, 0.056, -0.325 + i * 0.052], id, [0.024, 0.010, 0.026], steel, [0.88, 0.26, 0, 2]);
    }
    // 3. Fluted barrel + gas block + muzzle brake
    pushPart([0, 0.024, -0.400], id, [0.022, 0.022, 0.220], steel, [0.92, 0.22, 0, 2]);
    pushPart([0, 0.036, -0.365], id, [0.030, 0.044, 0.036], charcoal, [0.80, 0.32, 0, 1]);
    pushPart([0, 0.024, -0.515], id, [0.030, 0.030, 0.052], gunmetal, [0.90, 0.24, 0, 2]);
    // 4. Tactical optic + glowing emerald holographic lenses
    pushPart([0, 0.088, 0.010], id, [0.046, 0.046, 0.120], charcoal, [0.72, 0.30, 0, 4]);
    pushPart([0, 0.088, -0.052], id, [0.038, 0.038, 0.010], [0.14, 1.35, 0.95, 1.0], [0.10, 0.15, 0, 5]);
    pushPart([0, 0.088, 0.072], id, [0.036, 0.036, 0.010], [0.18, 1.25, 0.72, 1.0], [0.10, 0.15, 0, 5]);
    // 5. Articulated charging handle stem + amber T-bar + latch (0..78mm travel)
    const handleZ = 0.125 + pullM;
    if (pullM > 0.002) {
      pushPart([0, 0.054, 0.115 + pullM * 0.5], id, [0.016, 0.012, pullM + 0.025], steel, [0.95, 0.18, 0, 2]);
    }
    pushPart([0, 0.056, handleZ], id, [0.072, 0.018, 0.022], amberLatch, [0.82, 0.22, 0, 6]);
    const latchRad = pullM > 0.001 ? 0.32 : 0.0;
    pushPart([-0.038, 0.056, handleZ + 0.008], mat4RotationYxz(latchRad, 0, 0), [0.026, 0.014, 0.014], [1.90, 1.25, 0.30, 1.0], [0.70, 0.25, 0, 6]);
    // 6. Articulated magazine (tilts on M)
    const magRot = mat4RotationYxz(0, 0.14 + (this.fpsMagTilted ? 0.42 : 0), 0);
    pushPart([0, -0.105, -0.048], magRot, [0.028, 0.155, 0.064], fdeTan, [0.30, 0.60, 0.10, 3]);
    pushPart([0, -0.184, -0.058], magRot, [0.034, 0.016, 0.072], charcoal, [0.60, 0.42, 0, 1]);
    // 7. Pistol grip + trigger guard
    pushPart([0, -0.095, 0.105], mat4RotationYxz(0, -0.34, 0), [0.032, 0.115, 0.044], charcoal, [0.25, 0.72, 0, 1]);
    pushPart([0, -0.055, 0.035], id, [0.014, 0.008, 0.062], gunmetal, [0.80, 0.35, 0, 1]);
    // 8. Buffer tube + buttstock
    pushPart([0, 0.022, 0.215], id, [0.032, 0.032, 0.185], gunmetal, [0.84, 0.30, 0, 1]);
    pushPart([0, -0.006, 0.285], id, [0.044, 0.120, 0.145], fdeTan, [0.25, 0.65, 0.12, 3]);
    // 9. 5,000 km LWC workbench & glowing cyan precision ruler bar
    this.pushWorldBox(cam.origin, [CARBINE_5000KM_POS_UM[0], CARBINE_5000KM_POS_UM[1] - 280_000n, CARBINE_5000KM_POS_UM[2]], 0, 1.8, 0.04, 1.2, 0, 0, 0, [0.14, 0.18, 0.24, 1.0], [0.15, 0.85, 0.40, 0.0]);
    this.pushWorldBox(cam.origin, [CARBINE_5000KM_POS_UM[0], CARBINE_5000KM_POS_UM[1] - 255_000n, CARBINE_5000KM_POS_UM[2] - 180_000n], 0, 0.90, 0.008, 0.018, 0, 0, 0, [0.18, 1.10, 1.25, 1.0], [0.1, 0.3, 0.0, 8.0]);
  }

  renderFrame() {
    if (!this.webgpuActive || !this.device || !this.ctx) return;
    this.resizeCanvas();
    const w = this.canvas.width;
    const h = this.canvas.height;

    const cam = this.mode === "qinghe"
      ? this.camera.resolveView(this.scoutPosUm, this.crouched)
      : this.resolveFpsCamera();
    this.lastCamView = cam;

    const targetRel = camRelMeters(cam.target, cam.origin);
    const fwd = normalize3(targetRel[0], targetRel[1], targetRel[2]);
    const cy = cross3(fwd, [0, 1, 0]);
    const upRef = dot3(cy, cy) > 1e-6 ? [0, 1, 0] : [0, 0, 1];
    const view = lookAtRh([0, 0, 0], targetRel, upRef);
    const proj = perspectiveRhZeroToOne(cam.fovY, w / h, cam.zNear, cam.zFar);
    const viewProj = mat4Mul(proj, view);
    this.lastViewProj = viewProj;

    // Live frustum culling of distilled meshlets.bin bounding spheres (in Qinghe scene).
    if (this.mode === "qinghe" && this.meshletsInfo.spheres.length > 0) {
      const planes = extractFrustumPlanes(viewProj);
      const anchorRel = camRelMeters(this.anchorOriginUm, cam.origin);
      let vis = 0;
      for (const sp of this.meshletsInfo.spheres) {
        if (sphereInFrustum(planes, sp.cx + anchorRel[0], sp.cy + anchorRel[1], sp.cz + anchorRel[2], sp.radius)) {
          vis += 1;
        }
      }
      this.visibleMeshlets = vis;
    } else {
      this.visibleMeshlets = this.meshletsInfo.meshletCount;
    }

    // Stage draws & dynamic point lights FIRST so g_frame receives the exact current-frame lights.
    this.beginFrameDraws();
    if (this.mode === "qinghe") this.buildQingheDraws(cam);
    else this.buildFpsCarbineDraws(cam);

    const useColdNight = this.mode === "qinghe" && this.materialLayers >= 16;
    // Populate g_frame (688 bytes: view_proj, sun, camera, fog, sky, lights, 16 point lights).
    this.frameStaging.fill(0);
    this.frameStaging.set(viewProj, 0);
    if (useColdNight) {
      const moonDir = normalize3(-0.46, 0.56, 0.68);
      this.frameStaging[16] = moonDir[0];
      this.frameStaging[17] = moonDir[1];
      this.frameStaging[18] = moonDir[2];
      this.frameStaging[19] = 0.88;
      this.frameStaging[20] = 0.38;
      this.frameStaging[21] = 0.56;
      this.frameStaging[22] = 0.98;
      this.frameStaging[23] = 0.24;
      this.frameStaging[24] = 0;
      this.frameStaging[25] = 0;
      this.frameStaging[26] = 0;
      this.frameStaging[27] = 1;
      // fog_color_density
      this.frameStaging[28] = 0.008;
      this.frameStaging[29] = 0.014;
      this.frameStaging[30] = 0.028;
      this.frameStaging[31] = 0.016;
      // sky_zenith_exposure
      this.frameStaging[32] = 0.004;
      this.frameStaging[33] = 0.009;
      this.frameStaging[34] = 0.024;
      this.frameStaging[35] = 1.18;
      // sky_horizon_wetness
      this.frameStaging[36] = 0.012;
      this.frameStaging[37] = 0.020;
      this.frameStaging[38] = 0.040;
      this.frameStaging[39] = 0.78;
      // light_counts_flags (u32)
      this.frameStagingU32[40] = this.pointLights.length;
      this.frameStagingU32[41] = this.materialLayers;
      this.frameStagingU32[42] = 0b111;
      this.frameStagingU32[43] = this.frameCount >>> 0;
      for (let i = 0; i < this.pointLights.length; i++) {
        const pl = this.pointLights[i];
        const base = 44 + i * 8;
        this.frameStaging[base] = pl.posRadius[0];
        this.frameStaging[base + 1] = pl.posRadius[1];
        this.frameStaging[base + 2] = pl.posRadius[2];
        this.frameStaging[base + 3] = pl.posRadius[3];
        this.frameStaging[base + 4] = pl.colorIntensity[0];
        this.frameStaging[base + 5] = pl.colorIntensity[1];
        this.frameStaging[base + 6] = pl.colorIntensity[2];
        this.frameStaging[base + 7] = pl.colorIntensity[3];
      }
    } else {
      const sunDir = normalize3(0.55, 0.72, 0.42);
      this.frameStaging[16] = sunDir[0];
      this.frameStaging[17] = sunDir[1];
      this.frameStaging[18] = sunDir[2];
      this.frameStaging[19] = 3.2;
      this.frameStaging[20] = 1.0;
      this.frameStaging[21] = 0.89;
      this.frameStaging[22] = 0.74;
      this.frameStaging[23] = 0.95 * this.probesInfo.ambientGain;
      this.frameStaging[24] = 0;
      this.frameStaging[25] = 0;
      this.frameStaging[26] = 0;
      this.frameStaging[27] = 1;
      // fog_color_density (0 = off)
      this.frameStaging[28] = 0.065;
      this.frameStaging[29] = 0.085;
      this.frameStaging[30] = 0.135;
      this.frameStaging[31] = 0.0;
      // sky_zenith_exposure
      this.frameStaging[32] = 0.24;
      this.frameStaging[33] = 0.31;
      this.frameStaging[34] = 0.45;
      this.frameStaging[35] = 1.0;
      // sky_horizon_wetness
      this.frameStaging[36] = 0.065;
      this.frameStaging[37] = 0.085;
      this.frameStaging[38] = 0.135;
      this.frameStaging[39] = 0.0;
      // light_counts_flags (u32): point_lights=0, material_layers
      this.frameStagingU32[40] = 0;
      this.frameStagingU32[41] = this.materialLayers;
      this.frameStagingU32[42] = 0;
      this.frameStagingU32[43] = 0;
    }

    this.device.queue.writeBuffer(this.frameBuf, 0, this.frameStaging, 0, 172);
    if (this.drawQueue.length > 0) {
      this.device.queue.writeBuffer(this.drawBuf, 0, this.drawStaging, 0, (this.drawQueue.length * this.drawStride) / 4);
    }
    if (this.customVertCursor > 0) {
      this.device.queue.writeBuffer(this.vertexBuf, this.dynamicVertBase * 48, this.customVertsStaging, 0, this.customVertCursor * 12);
    }

    let colorView;
    try {
      colorView = this.ctx.getCurrentTexture().createView();
    } catch (_) {
      this.ctx.configure({ device: this.device, format: this.format, alphaMode: "opaque" });
      return;
    }

    const encoder = this.device.createCommandEncoder({ label: "nomos_webgpu_frame" });
    const pass = encoder.beginRenderPass({
      label: "nomos_pbr_pass",
      colorAttachments: [{
        view: colorView,
        clearValue: useColdNight ? NIGHT_CLEAR_COLOR : CLEAR_COLOR,
        loadOp: "clear",
        storeOp: "store",
      }],
      depthStencilAttachment: {
        view: this.depthView,
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    pass.setPipeline(this.pipeline);
    for (let i = 0; i < this.drawQueue.length; i++) {
      const d = this.drawQueue[i];
      pass.setBindGroup(0, this.bindGroup, [d.slot * this.drawStride]);
      pass.draw(d.vertexCount, 1, d.vertexStart, 0);
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.frameCount += 1;
  }

  // ==========================================================================
  // 8. Spacebar-Pause Exact Inverse view_proj 3D-SoM Raycast Selection
  // ==========================================================================

  projectWorldPointToPixel(posUm) {
    const pRel = camRelMeters(posUm, this.lastCamView.origin);
    const clip = mulMat4Vec4(this.lastViewProj, [pRel[0], pRel[1], pRel[2], 1.0]);
    if (clip[3] <= 1e-6) return null;
    const ndcX = clip[0] / clip[3];
    const ndcY = clip[1] / clip[3];
    const ndcZ = clip[2] / clip[3];
    if (ndcZ < 0 || ndcZ > 1) return null;
    return [
      (ndcX * 0.5 + 0.5) * this.canvas.width,
      (0.5 - ndcY * 0.5) * this.canvas.height,
      ndcZ,
    ];
  }

  raycastSelectAtPixel(px, py) {
    if (this.mode !== "qinghe") return null;
    const w = this.canvas.width;
    const h = this.canvas.height;
    if (w <= 0 || h <= 0) return null;
    const invVP = mat4Invert(this.lastViewProj);
    if (!invVP) return null;

    const ndcX = (px / w) * 2.0 - 1.0;
    const ndcY = 1.0 - (py / h) * 2.0;
    const pNear = mulMat4Vec4(invVP, [ndcX, ndcY, 0.0, 1.0]);
    const pFar = mulMat4Vec4(invVP, [ndcX, ndcY, 1.0, 1.0]);
    if (Math.abs(pNear[3]) < 1e-9 || Math.abs(pFar[3]) < 1e-9) return null;
    const nx = pNear[0] / pNear[3], ny = pNear[1] / pNear[3], nz = pNear[2] / pNear[3];
    const fx = pFar[0] / pFar[3], fy = pFar[1] / pFar[3], fz = pFar[2] / pFar[3];
    const rayDir = normalize3(fx - nx, fy - ny, fz - nz);

    let best = null;
    for (let idx = 0; idx < this.liveEntities.length; idx++) {
      const ent = this.liveEntities[idx];
      if (isEntityHiddenByCutaway(ent, this.cutawayActive, this.prefabMeshes)) continue;
      const aabb = entityWorldAabbUm(ent, this.cutawayActive);
      const minRel = camRelMeters(aabb.minUm, this.lastCamView.origin);
      const maxRel = camRelMeters(aabb.maxUm, this.lastCamView.origin);
      const tNear = intersectRayAabbSlab(rayDir, minRel, maxRel);
      if (tNear === null) continue;
      const badgeId = idx + 1;
      if (!best || tNear < best.tNear || (tNear === best.tNear && badgeId < best.badgeId)) {
        best = { tNear, badgeId, ent };
      }
    }
    if (!best) return null;

    const hitWorldPosUm = [
      this.lastCamView.origin[0] + BigInt(Math.round(rayDir[0] * best.tNear * 1e6)),
      this.lastCamView.origin[1] + BigInt(Math.round(rayDir[1] * best.tNear * 1e6)),
      this.lastCamView.origin[2] + BigInt(Math.round(rayDir[2] * best.tNear * 1e6)),
    ];
    const cellId = cellIdFromPosUm(hitWorldPosUm);
    const worldPosUmNum = best.ent.worldPosUm.map((v) => Number(v));
    const hitPosUmNum = hitWorldPosUm.map((v) => Number(v));
    const hitPosM = hitPosUmNum.map((v) => Number((v * 1e-6).toFixed(4)));
    const anchorObj = {
      paused_at_tick: this.tick,
      selected_som_badge_id: best.badgeId,
      selected_entity_id: best.ent.id,
      prefab: best.ent.prefab,
      world_pos_um: worldPosUmNum,
      hit_world_pos_um: hitPosUmNum,
      hit_world_pos_m: hitPosM,
      cell_id: cellId,
      director_note: `WebGPU 3D-SoM anchor on [#${best.badgeId}] ${best.ent.id}`,
    };
    this.selectedEntity = {
      badgeId: best.badgeId,
      id: best.ent.id,
      prefab: best.ent.prefab,
      worldPosUm: worldPosUmNum,
      worldPosM: worldPosUmNum.map((v) => Number((v * 1e-6).toFixed(4))),
      hitWorldPosUm: hitPosUmNum,
      cellId,
      anchorJson: JSON.stringify(anchorObj, null, 2),
    };
    this.renderFrame();
    this.updateHud();
    return this.selectedEntity;
  }

  selectEntityById(idOrBadge) {
    if (this.mode !== "qinghe") this.setMode("qinghe");
    this.paused = true;
    this.renderFrame();
    const target = typeof idOrBadge === "number"
      ? this.liveEntities[idOrBadge - 1]
      : this.liveEntities.find((e) => e.id === idOrBadge);
    if (!target) return null;

    const aabb = entityWorldAabbUm(target, this.cutawayActive);
    const mid = [
      (aabb.minUm[0] + aabb.maxUm[0]) / 2n,
      (aabb.minUm[1] + aabb.maxUm[1]) / 2n,
      (aabb.minUm[2] + aabb.maxUm[2]) / 2n,
    ];
    // Try AABB center first, then top & corner samples so real inverse-VP raycast hits target cleanly.
    const samples = [
      mid,
      [mid[0], aabb.maxUm[1] - 50_000n, mid[2]],
      [aabb.minUm[0] + 100_000n, mid[1], aabb.maxUm[2] - 100_000n],
      [aabb.maxUm[0] - 100_000n, mid[1], aabb.minUm[2] + 100_000n],
    ];
    let lastHit = null;
    for (const pt of samples) {
      const proj = this.projectWorldPointToPixel(pt);
      if (!proj) continue;
      const hit = this.raycastSelectAtPixel(proj[0], proj[1]);
      if (hit) {
        lastHit = hit;
        if (hit.id === target.id) return hit;
      }
    }
    return lastHit;
  }

  // ==========================================================================
  // 9. Parity Check, Mode Controls, HUD Updates & Events
  // ==========================================================================

  runParityCheck() {
    if (!this.hasParity) {
      this.showToast("WASM parity export unavailable", 2400);
      return { ticks: 0, parityHex: null, parityMatched: false, expectedHex: EXPECTED_PARITY_HEX };
    }
    const ticks = this.wasm.nomos_parity_run(0) >>> 0;
    const hex = this.readBlake3Hex((i) => this.wasm.nomos_parity_digest_byte(2, i));
    this.parityHex = hex;
    this.parityMatched = ticks === 1000 && hex === EXPECTED_PARITY_HEX;
    this.dom.badgeParity.classList.remove("hidden");
    if (this.parityMatched) {
      this.dom.badgeParity.className = "pill pill-emerald";
      this.dom.badgeParity.textContent = `[MATCH NATIVE ARM64] ${hex.slice(0, 12)}…`;
      this.dom.badgeParity.title = `1,000-tick combined_trajectory_blake3: ${hex}`;
      this.showToast(`1,000-TICK PARITY MATCH NATIVE ARM64 (${hex.slice(0, 16)})`, 3500);
    } else {
      this.dom.badgeParity.className = "pill pill-crimson";
      this.dom.badgeParity.textContent = `[MISMATCH] ${hex.slice(0, 12)}`;
      this.showToast(`PARITY MISMATCH: ${hex.slice(0, 16)}`, 4000);
    }
    return { ticks, parityHex: hex, parityMatched: this.parityMatched, expectedHex: EXPECTED_PARITY_HEX };
  }

  setMode(nextMode) {
    const m = nextMode === "fps" ? "fps" : "qinghe";
    if (this.mode === m) return this.getState();
    this.mode = m;
    if (m === "fps") {
      this.paused = false;
      this.stepFpsWasm();
      this.showToast("MODE: 5,000km LWC 10cm Articulated Rifle Inspection", 2000);
    } else {
      this.showToast("MODE: Qinghe 1122 Mission 01", 2000);
    }
    this.renderFrame();
    this.updateHud();
    return this.getState();
  }

  setCameraRig(n) {
    this.camera.switchRig(n, this.scoutPosUm, this.scoutYawUrad, this.crouched);
    this.renderFrame();
    this.updateHud();
    return this.getState();
  }

  setCutaway(active) {
    this.cutawayActive = Boolean(active);
    this.renderFrame();
    this.updateHud();
    return this.getState();
  }

  setPaused(flag) {
    this.paused = Boolean(flag);
    this.renderFrame();
    this.updateHud();
    return this.getState();
  }

  setFpsBoltMm(mm) {
    const clampedUm = Math.round(clamp(Number(mm) || 0, 0, 78) * 1000);
    this.fpsBoltUm = clampedUm;
    this.fpsTargetBoltUm = clampedUm;
    this.stepFpsWasm();
    this.renderFrame();
    this.updateHud();
    return this.getState();
  }

  resetMission() {
    if (this.mode === "qinghe") {
      if (this.hasM01 && typeof this.wasm.nomos_m01_reset === "function") {
        this.wasm.nomos_m01_reset();
        this.syncFromM01Wasm();
      }
      this.paused = false;
      this.selectedEntity = null;
      this.activeTracer = null;
      this.showToast("MISSION 01 RESET (30/30 AMMO)", 1800);
    } else {
      this.fpsBoltUm = 0;
      this.fpsTargetBoltUm = 0;
      this.fpsMagTilted = false;
      this.fpsOrbitYawUrad = 820_000;
      this.fpsOrbitPitchUrad = 310_000;
      this.fpsInspectDistUm = 250_000;
      this.stepFpsWasm();
      this.showToast("5,000km CARBINE RIG RESET", 1800);
    }
    this.renderFrame();
    this.updateHud();
    return this.getState();
  }

  handleDiscreteKey(code) {
    if (code === "Tab") {
      this.setMode(this.mode === "qinghe" ? "fps" : "qinghe");
      return true;
    }
    if (code === "KeyH") {
      this.resetMission();
      return true;
    }
    if (this.mode === "qinghe") {
      if (code === "Space") { this.setPaused(!this.paused); return true; }
      if (code === "KeyR") { this.setCutaway(!this.cutawayActive); return true; }
      if (code === "Digit1") { this.setCameraRig(1); return true; }
      if (code === "Digit2") { this.setCameraRig(2); return true; }
      if (code === "Digit3") { this.setCameraRig(3); return true; }
      if (code === "Digit4") { this.setCameraRig(4); return true; }
      if (code === "KeyC") { this.pendingCrouch = true; return true; }
      if (code === "KeyF") { this.pendingFire = true; return true; }
      if (code === "KeyE" && this.camera.rig !== 4) { this.pendingTakedown = true; return true; }
    } else {
      if (code === "KeyF") { this.fpsTargetBoltUm = CHARGING_HANDLE_MAX_UM; return true; }
      if (code === "KeyG") { this.fpsTargetBoltUm = 0; return true; }
      if (code === "KeyM") { this.fpsMagTilted = !this.fpsMagTilted; this.renderFrame(); return true; }
    }
    if (code === "Equal" || code === "NumpadAdd") {
      if (this.mode === "qinghe") this.camera.zoom(1.5);
      else this.fpsInspectDistUm = clamp(this.fpsInspectDistUm - 25_000, 100_000, 380_000);
      this.renderFrame();
      return true;
    }
    if (code === "Minus" || code === "NumpadSubtract") {
      if (this.mode === "qinghe") this.camera.zoom(-1.5);
      else this.fpsInspectDistUm = clamp(this.fpsInspectDistUm + 25_000, 100_000, 380_000);
      this.renderFrame();
      return true;
    }
    return false;
  }

  stepKey(code, holdTicks = 1) {
    const ticks = Math.max(0, Math.trunc(holdTicks));
    const continuous = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]);
    if (continuous.has(code)) {
      this.keys.add(code);
      for (let i = 0; i < Math.max(1, ticks); i++) this.stepSimulationTick();
      this.keys.delete(code);
    } else {
      this.handleDiscreteKey(code);
      if (code === "KeyC" || code === "KeyE" || code === "KeyF" || code === "KeyG") {
        for (let i = 0; i < Math.max(1, ticks); i++) this.stepSimulationTick();
      }
    }
    this.renderFrame();
    this.updateHud();
    return this.getState();
  }

  updateHud() {
    const isQinghe = this.mode === "qinghe";
    this.dom.badgeMode.textContent = isQinghe ? "QINGHE 1122 M01" : "FPS 5000KM LWC";
    this.dom.valTick.textContent = String(isQinghe ? this.tick : this.fpsTick);
    this.dom.valFps.textContent = String(this.fps);
    this.dom.badgeGpu.textContent = `WebGPU ${this.format}`;
    this.dom.badgeGpu.title = `Adapter: ${this.adapterName} | Format: ${this.format}`;
    this.dom.badgeGpu.className = "pill pill-cyan";

    this.dom.rigGroup.classList.toggle("hidden", !isQinghe);
    this.dom.clusterQinghe.classList.toggle("hidden", !isQinghe);
    this.dom.clusterFps.classList.toggle("hidden", isQinghe);
    this.dom.btnMode.textContent = isQinghe ? "Tab: 5000km FPS" : "Tab: Qinghe M01";

    for (const btn of this.dom.rigBtns) {
      btn.classList.toggle("active", Number(btn.dataset.rig) === this.camera.rig);
    }

    if (isQinghe) {
      this.dom.valAmmo.textContent = `${this.ammo}/${this.ammoMax}`;
      this.dom.valAmmo.style.color = this.ammo <= 5 ? "var(--amber)" : "var(--cyan)";
      this.dom.valStance.textContent = this.crouched ? "CROUCH" : "STAND";
      this.dom.valStance.style.color = this.crouched ? "var(--emerald)" : "var(--dim)";
      this.dom.badgeAlert.textContent = this.alertState;
      this.dom.badgeAlert.className = this.alertState === "UNAWARE"
        ? "pill pill-emerald"
        : this.alertState === "SUSPICIOUS"
          ? "pill pill-amber"
          : "pill pill-crimson";
      const aliveCount = this.sentries.filter((s) => s.alive).length;
      this.dom.valObj.textContent = this.objectiveComplete ? "OBJ:DONE" : `G:${aliveCount}/${this.sentries.length || 3}`;
      this.dom.valObj.style.color = this.objectiveComplete ? "var(--emerald)" : "var(--text)";
      this.dom.btnCutaway.textContent = this.cutawayActive ? "CUT:ON [R]" : "CUT:OFF [R]";
      this.dom.btnCutaway.classList.toggle("active-amber", this.cutawayActive);
    } else {
      const t = this.fpsTelemetry;
      this.dom.valBolt.textContent = `${t.boltMm.toFixed(1)}mm`;
      this.dom.valLwcErr.textContent = `ERR:${t.cameraRelErrMm.toFixed(4)}mm vs NAIVE:${Math.round(t.naiveF32ErrMm)}mm`;
    }

    const mb = (this.bundleBytes / (1024 * 1024)).toFixed(2);
    this.dom.badgeBundle.textContent = `${mb} MB / 25 MB`;
    this.dom.badgeBundle.className = this.bundleBytes <= 25 * 1024 * 1024 ? "pill pill-emerald" : "pill pill-crimson";

    // Pause / 3D-SoM panel
    const showSom = isQinghe && this.paused;
    this.dom.somPanel.classList.toggle("hidden", !showSom);
    if (showSom) {
      if (this.selectedEntity) {
        const s = this.selectedEntity;
        this.dom.somMeta.textContent =
          `[#${s.badgeId}] ${s.id} (${s.prefab}) | ` +
          `WorldPos: (${s.worldPosM.map((v) => v.toFixed(2)).join(", ")}) m | ` +
          `μm: (${s.worldPosUm.join(", ")}) | Cell: (${s.cellId.join(", ")})`;
        this.dom.somJson.textContent = s.anchorJson;
        this.dom.somJson.classList.remove("hidden");
        this.dom.somActions.classList.remove("hidden");
      } else {
        this.dom.somMeta.textContent = "Left-click any 3D entity in the scene to raycast-anchor its exact micrometer WorldPos & CellId.";
        this.dom.somJson.classList.add("hidden");
        this.dom.somActions.classList.add("hidden");
      }
    }

    const showCrosshair = isQinghe && (this.paused || this.camera.rig === 2 || this.camera.rig === 3);
    this.dom.crosshair.classList.toggle("hidden", !showCrosshair);
    this.dom.crosshair.classList.toggle("paused", this.paused);

    const activePos = isQinghe ? this.scoutPosUm : CARBINE_5000KM_POS_UM;
    const cell = cellIdFromPosUm(activePos);
    const xm = (Number(activePos[0]) * 1e-6).toFixed(2);
    const ym = (Number(activePos[1]) * 1e-6).toFixed(2);
    const zm = (Number(activePos[2]) * 1e-6).toFixed(2);
    this.dom.valWorld.textContent = `WORLD:(${xm}, ${ym}, ${zm})m`;
    this.dom.valCell.textContent = `CELL:(${cell[0]}, ${cell[1]}, ${cell[2]})`;
    this.dom.valBlake3.innerHTML = `<span class="lbl">BLAKE3:</span><span>${this.simBlake3.slice(0, 16)}</span>`;
    this.dom.valBlake3.title = `SimWorld BLAKE3: ${this.simBlake3}`;
    this.dom.valAssets.innerHTML = `<span class="lbl">ML:</span><span>${this.visibleMeshlets}/${this.meshletsInfo.meshletCount}</span> <span class="lbl">SH:</span><span>${this.probesInfo.probeCount}</span>`;
    this.dom.valLegend.textContent = isQinghe
      ? "WASD:Move C:Crouch E:Takedown F:Fire R:Cutaway 1-4:Cam Drag/Arrows:Orbit Wheel:Zoom SPC:Pause+Click TAB:FPS H:Reset"
      : "TAB:Qinghe F:PullBolt G:ReleaseBolt M:TiltMag Drag/Arrows:Orbit Wheel/+/-:Zoom H:Reset";
  }

  bindEvents() {
    window.addEventListener("resize", () => {
      this.resizeCanvas();
      this.renderFrame();
    });

    window.addEventListener("keydown", (e) => {
      if (["Tab", "Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.code)) {
        e.preventDefault();
      }
      if (!e.repeat) this.handleDiscreteKey(e.code);
      this.keys.add(e.code);
    });
    window.addEventListener("keyup", (e) => {
      this.keys.delete(e.code);
    });

    this.canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.button !== 2) return;
      this.dragging = true;
      this.dragMoved = 0;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;
    });
    window.addEventListener("pointermove", (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastMouseX;
      const dy = e.clientY - this.lastMouseY;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;
      this.dragMoved += Math.hypot(dx, dy);
      const dyaw = Math.round(-dx * 4800);
      const dpitch = Math.round(dy * 4200);
      if (this.mode === "qinghe") this.camera.orbit(dyaw, dpitch);
      else this.orbitFps(dyaw, dpitch);
    });
    window.addEventListener("pointerup", (e) => {
      if (!this.dragging) return;
      this.dragging = false;
      if (e.button === 0 && this.dragMoved < 5 && this.paused && this.mode === "qinghe") {
        const rect = this.canvas.getBoundingClientRect();
        const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * this.canvas.width;
        const py = ((e.clientY - rect.top) / Math.max(1, rect.height)) * this.canvas.height;
        const hit = this.raycastSelectAtPixel(px, py);
        if (hit) this.showToast(`ANCHORED [#${hit.badgeId}] ${hit.id}`, 2200);
      }
    });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const steps = e.deltaY < 0 ? 1.0 : -1.0;
      if (this.mode === "qinghe") this.camera.zoom(steps);
      else this.fpsInspectDistUm = clamp(this.fpsInspectDistUm - Math.round(steps * 20_000), 100_000, 380_000);
    }, { passive: false });

    for (const btn of this.dom.rigBtns) {
      btn.addEventListener("click", () => this.setCameraRig(Number(btn.dataset.rig)));
    }
    this.dom.btnCutaway.addEventListener("click", () => this.setCutaway(!this.cutawayActive));
    this.dom.btnMode.addEventListener("click", () => this.setMode(this.mode === "qinghe" ? "fps" : "qinghe"));
    this.dom.btnParity.addEventListener("click", () => this.runParityCheck());
    this.dom.btnResume.addEventListener("click", () => this.setPaused(false));
    this.dom.btnBoltPull.addEventListener("click", () => { this.fpsTargetBoltUm = CHARGING_HANDLE_MAX_UM; });
    this.dom.btnBoltRel.addEventListener("click", () => { this.fpsTargetBoltUm = 0; });
    this.dom.btnClearAnchor.addEventListener("click", () => {
      this.selectedEntity = null;
      this.renderFrame();
      this.updateHud();
    });
    this.dom.btnCopyAnchor.addEventListener("click", async () => {
      if (!this.selectedEntity) return;
      try {
        await navigator.clipboard.writeText(this.selectedEntity.anchorJson);
        this.showToast("Copied director_anchor.json", 1800);
      } catch (_) {
        this.showToast("Clipboard blocked — use Download", 2000);
      }
    });
    this.dom.btnDlAnchor.addEventListener("click", () => {
      if (!this.selectedEntity) return;
      const blob = new Blob([this.selectedEntity.anchorJson], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "director_anchor.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      this.showToast("Downloaded director_anchor.json", 1800);
    });
  }

  getState() {
    return {
      ready: this.ready,
      webgpuActive: this.webgpuActive,
      adapterName: this.adapterName,
      format: this.format,
      mode: this.mode,
      frameCount: this.frameCount,
      tick: this.mode === "qinghe" ? this.tick : this.fpsTick,
      fps: this.fps,
      rig: this.camera.rig,
      ammo: this.ammo,
      ammoMax: this.ammoMax,
      crouched: this.crouched,
      alertState: this.alertState,
      cutawayActive: this.cutawayActive,
      paused: this.paused,
      selectedEntity: this.selectedEntity,
      simBlake3: this.simBlake3,
      parityHex: this.parityHex,
      parityMatched: this.parityMatched,
      bundleBytes: this.bundleBytes,
      meshletCount: this.meshletsInfo.meshletCount,
      visibleMeshlets: this.visibleMeshlets,
      probeCount: this.probesInfo.probeCount,
      wasmLoaded: this.wasmLoaded,
      canvasWidth: this.canvas.width,
      canvasHeight: this.canvas.height,
      fpsTelemetry: { ...this.fpsTelemetry },
    };
  }

  exposeVerificationApi() {
    window.__NOMOS_WEB__ = {
      getState: () => this.getState(),
      stepKey: (code, holdTicks = 1) => this.stepKey(code, holdTicks),
      setCameraRig: (n) => this.setCameraRig(n),
      setCutaway: (flag) => this.setCutaway(flag),
      setPaused: (flag) => this.setPaused(flag),
      selectEntityById: (id) => this.selectEntityById(id),
      setMode: (mode) => this.setMode(mode),
      setFpsBoltMm: (mm) => this.setFpsBoltMm(mm),
      runParityCheck: () => this.runParityCheck(),
      resetMission: () => this.resetMission(),
    };
  }

  loop(ts) {
    const dt = Math.min(0.1, Math.max(0, (ts - this._lastRafTs) * 0.001));
    this._lastRafTs = ts;
    this._simAccum += dt;
    while (this._simAccum >= 0.05) {
      this._simAccum -= 0.05;
      this.stepSimulationTick();
    }

    this.renderFrame();

    this._fpsFrames += 1;
    if (ts - this._fpsWindowStart >= 500) {
      this.fps = Math.round((this._fpsFrames * 1000) / Math.max(1, ts - this._fpsWindowStart));
      this._fpsFrames = 0;
      this._fpsWindowStart = ts;
    }
    this.updateHud();
    requestAnimationFrame((nextTs) => this.loop(nextTs));
  }
}

const runtime = new NomosWebGpuRuntime();
runtime.init().catch((err) => {
  console.error("[Nomos WebGPU] Boot error:", err);
  runtime.showFallback(err instanceof Error ? err.message : String(err));
});
