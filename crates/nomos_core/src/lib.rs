#![forbid(unsafe_code)]
//! `nomos_core` — Authoritative Spatial, Temporal & Deterministic Math Microkernel.
//!
//! Architectural Laws Enforced:
//! 1. **Single Authoritative Coordinate**: [`WorldPos`] wraps `glam::I64Vec3` at `1 unit = 1 μm`
//!    in a right-handed `Y-Up, -Z Forward` coordinate system (`±9.22 × 10^9 km` uniform precision).
//! 2. **O(1) Pure-Integer Partitioning**: [`CellId`] derives via `div_euclid(64_000_000)`.
//! 3. **Overflow-Free Relative Projection**: Camera-relative `f32` (`glam::Vec3`) and physics-region
//!    `f64` (`glam::DVec3`) conversions compute deltas in `i128` before scaling to meters.
//! 4. **Bit-Deterministic Time & Math**: Logical [`Tick`] replaces wall-clock timers; [`math::DetMath`]
//!    routes all transcendental functions through pure-Rust IEEE-754 software `libm`.

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, I64Vec3, IVec3, Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

/// Engine architecture contract version string.
pub const ENGINE_ARCH_VERSION: &str = "2.0.0";

/// 1 millimeter in micrometers (`1,000 μm`).
pub const MICROMETERS_PER_MILLIMETER: i64 = 1_000;

/// 1 centimeter in micrometers (`10,000 μm`).
pub const MICROMETERS_PER_CENTIMETER: i64 = 10_000;

/// 1 meter in micrometers (`1,000,000 μm`).
pub const MICROMETERS_PER_METER: i64 = 1_000_000;

/// Authoritative spatial streaming / AOI cell edge length in micrometers (`64 m = 64,000,000 μm`).
pub const CELL_SIZE_MICROMETERS: i64 = 64 * MICROMETERS_PER_METER;

/// Authoritative 64-bit signed micrometer fixed-point world coordinate (`1 unit = 1 μm`).
///
/// Coordinate convention: Right-Handed, `+X` Right, `+Y` Up, `-Z` Forward.
#[repr(transparent)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct WorldPos(pub I64Vec3);

impl WorldPos {
    /// World origin `(0, 0, 0)`.
    pub const ZERO: Self = Self(I64Vec3::ZERO);

    /// `+1 m` along `+X` (Right).
    pub const UNIT_RIGHT_1M: Self = Self(I64Vec3::new(MICROMETERS_PER_METER, 0, 0));

    /// `+1 m` along `+Y` (Up).
    pub const UNIT_UP_1M: Self = Self(I64Vec3::new(0, MICROMETERS_PER_METER, 0));

    /// `+1 m` along `-Z` (Forward in Right-Handed Y-Up convention).
    pub const UNIT_FORWARD_1M: Self = Self(I64Vec3::new(0, 0, -MICROMETERS_PER_METER));

    /// Constructs a [`WorldPos`] directly from signed micrometer coordinates.
    #[inline]
    pub const fn from_micrometers(x_um: i64, y_um: i64, z_um: i64) -> Self {
        Self(I64Vec3::new(x_um, y_um, z_um))
    }

    /// Checked construction from integer millimeters (`1 mm = 1,000 μm`).
    #[inline]
    pub fn from_millimeters(x_mm: i64, y_mm: i64, z_mm: i64) -> Option<Self> {
        Some(Self(I64Vec3::new(
            x_mm.checked_mul(MICROMETERS_PER_MILLIMETER)?,
            y_mm.checked_mul(MICROMETERS_PER_MILLIMETER)?,
            z_mm.checked_mul(MICROMETERS_PER_MILLIMETER)?,
        )))
    }

    /// Checked construction from integer meters (`1 m = 1,000,000 μm`).
    #[inline]
    pub fn from_meters_i64(x_m: i64, y_m: i64, z_m: i64) -> Option<Self> {
        Some(Self(I64Vec3::new(
            x_m.checked_mul(MICROMETERS_PER_METER)?,
            y_m.checked_mul(MICROMETERS_PER_METER)?,
            z_m.checked_mul(MICROMETERS_PER_METER)?,
        )))
    }

    /// Checked translation by a micrometer delta vector.
    #[inline]
    pub fn checked_translate(self, delta_um: I64Vec3) -> Option<Self> {
        Some(Self(I64Vec3::new(
            self.0.x.checked_add(delta_um.x)?,
            self.0.y.checked_add(delta_um.y)?,
            self.0.z.checked_add(delta_um.z)?,
        )))
    }

    /// Saturating translation by a micrometer delta vector.
    #[inline]
    pub fn saturating_translate(self, delta_um: I64Vec3) -> Self {
        Self(I64Vec3::new(
            self.0.x.saturating_add(delta_um.x),
            self.0.y.saturating_add(delta_um.y),
            self.0.z.saturating_add(delta_um.z),
        ))
    }

    /// Checked `O(1)` pure-integer derivation of the 64-meter [`CellId`] via `div_euclid(64_000_000)`.
    ///
    /// Returns `None` only if any quotient exceeds `i32::MIN..=i32::MAX` (beyond `±1.37 × 10^8 km`).
    #[inline]
    pub fn try_cell_id(self) -> Option<CellId> {
        let qx = self.0.x.div_euclid(CELL_SIZE_MICROMETERS);
        let qy = self.0.y.div_euclid(CELL_SIZE_MICROMETERS);
        let qz = self.0.z.div_euclid(CELL_SIZE_MICROMETERS);
        Some(CellId(IVec3::new(
            i32::try_from(qx).ok()?,
            i32::try_from(qy).ok()?,
            i32::try_from(qz).ok()?,
        )))
    }

    /// `O(1)` pure-integer derivation of the 64-meter [`CellId`] via `div_euclid(64_000_000)`,
    /// saturating to `i32` bounds at extreme cosmic distances (`> 1.37 × 10^8 km`).
    #[inline]
    pub fn cell_id(self) -> CellId {
        let clamp_i32 =
            |q: i64| -> i32 { q.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32 };
        CellId(IVec3::new(
            clamp_i32(self.0.x.div_euclid(CELL_SIZE_MICROMETERS)),
            clamp_i32(self.0.y.div_euclid(CELL_SIZE_MICROMETERS)),
            clamp_i32(self.0.z.div_euclid(CELL_SIZE_MICROMETERS)),
        ))
    }

    /// Non-negative cell-local micrometer offset in `[0, 64_000_000)` per axis via `rem_euclid`.
    #[inline]
    pub const fn cell_local_offset_um(self) -> I64Vec3 {
        I64Vec3::new(
            self.0.x.rem_euclid(CELL_SIZE_MICROMETERS),
            self.0.y.rem_euclid(CELL_SIZE_MICROMETERS),
            self.0.z.rem_euclid(CELL_SIZE_MICROMETERS),
        )
    }

    /// Exact `i128` signed micrometer displacement `self - origin` (immune to `i64` overflow).
    #[inline]
    pub const fn delta_um_i128(self, origin: Self) -> [i128; 3] {
        [
            (self.0.x as i128) - (origin.0.x as i128),
            (self.0.y as i128) - (origin.0.y as i128),
            (self.0.z as i128) - (origin.0.z as i128),
        ]
    }

    /// Overflow-free Manhattan distance in micrometers using `i128` intermediates.
    #[inline]
    pub const fn manhattan_distance_um(self, other: Self) -> u128 {
        let [dx, dy, dz] = self.delta_um_i128(other);
        dx.unsigned_abs() + dy.unsigned_abs() + dz.unsigned_abs()
    }

    /// Checked exact squared Euclidean distance in `μm²` (`None` only if sum overflows `u128`).
    #[inline]
    pub fn distance_squared_um(self, other: Self) -> Option<u128> {
        let [dx, dy, dz] = self.delta_um_i128(other);
        let ax = dx.unsigned_abs();
        let ay = dy.unsigned_abs();
        let az = dz.unsigned_abs();
        let x2 = ax.checked_mul(ax)?;
        let y2 = ay.checked_mul(ay)?;
        let z2 = az.checked_mul(az)?;
        x2.checked_add(y2)?.checked_add(z2)
    }

    /// Converts [`WorldPos`] into camera-relative single-precision meters (`glam::Vec3`)
    /// using `i128` subtraction before integer/remainder meter scaling to eliminate float jitter
    /// and prevent `i64` subtraction overflow across arbitrary coordinates.
    #[inline]
    pub fn camera_relative_meters_f32(self, camera_origin: Self) -> Vec3 {
        let [dx, dy, dz] = self.delta_um_i128(camera_origin);
        Vec3::new(
            i128_um_to_meters_f32(dx),
            i128_um_to_meters_f32(dy),
            i128_um_to_meters_f32(dz),
        )
    }

    /// Converts [`WorldPos`] into region-relative double-precision meters (`glam::DVec3`)
    /// for feeding deterministic double-precision physics (`oxijolt` `RVec3`).
    #[inline]
    pub fn region_relative_meters_f64(self, region_origin: Self) -> DVec3 {
        let [dx, dy, dz] = self.delta_um_i128(region_origin);
        DVec3::new(
            i128_um_to_meters_f64(dx),
            i128_um_to_meters_f64(dy),
            i128_um_to_meters_f64(dz),
        )
    }

    /// Converts region-relative double-precision meters (`oxijolt` `RVec3`) back into an
    /// authoritative [`WorldPos`] in integer micrometers.
    ///
    /// Rejects non-finite components, offsets exceeding `9.0e12 m` (preventing `f64 -> i128`
    /// overflow/UB), and sums that overflow `i64`.
    #[inline]
    pub fn from_region_relative_meters_f64(
        region_origin: Self,
        local_meters: DVec3,
    ) -> Option<Self> {
        Some(Self(I64Vec3::new(
            meters_f64_to_world_axis_um(region_origin.0.x, local_meters.x)?,
            meters_f64_to_world_axis_um(region_origin.0.y, local_meters.y)?,
            meters_f64_to_world_axis_um(region_origin.0.z, local_meters.z)?,
        )))
    }

    /// Builds a right-handed (`+Y` Up, `-Z` Forward) camera-relative transform matrix
    /// `T(camera_relative_meters) * R_y(yaw) * R_x(pitch)` using strictly L1-deterministic
    /// software `libm` trigonometry (zero `f32::sin_cos` intrinsics).
    ///
    /// Matches `nomos_world_ir` yaw convention: at `yaw = +π/2` (`+1_570_796` μrad),
    /// forward `(0, 0, -1)` rotates to West `(-1, 0, 0)`.
    #[inline]
    pub fn camera_relative_transform_f32(
        self,
        camera_origin: Self,
        yaw_micro_rad: i32,
        pitch_micro_rad: i32,
    ) -> Mat4 {
        let t = self.camera_relative_meters_f32(camera_origin);
        let (sy, cy) = math::DetMath::sin_cos_f32((yaw_micro_rad as f32) * 1e-6_f32);
        let (sp, cp) = math::DetMath::sin_cos_f32((pitch_micro_rad as f32) * 1e-6_f32);
        let c = math::DetMath::canonicalize_f32;

        Mat4::from_cols(
            Vec4::new(c(cy), 0.0, c(-sy), 0.0),
            Vec4::new(c(sy * sp), c(cp), c(cy * sp), 0.0),
            Vec4::new(c(sy * cp), c(-sp), c(cy * cp), 0.0),
            Vec4::new(c(t.x), c(t.y), c(t.z), 1.0),
        )
    }
}

#[inline]
fn meters_f64_to_world_axis_um(origin_um: i64, local_meters: f64) -> Option<i64> {
    const MAX_ABS_METERS: f64 = 9.0e12;
    if !local_meters.is_finite() || local_meters.abs() > MAX_ABS_METERS {
        return None;
    }
    let trunc_m = libm::trunc(local_meters);
    let whole_m = trunc_m as i128;
    let frac_um = math::DetMath::round_f64((local_meters - trunc_m) * 1_000_000.0) as i128;
    let delta_um = whole_m * (MICROMETERS_PER_METER as i128) + frac_um;
    i64::try_from((origin_um as i128) + delta_um).ok()
}

#[inline]
fn i128_um_to_meters_f64(delta_um: i128) -> f64 {
    const M_UM: i128 = MICROMETERS_PER_METER as i128;
    let whole_meters = (delta_um / M_UM) as f64;
    let sub_meter_um = (delta_um % M_UM) as f64;
    math::DetMath::canonicalize_f64(whole_meters + (sub_meter_um / 1_000_000.0))
}

#[inline]
fn i128_um_to_meters_f32(delta_um: i128) -> f32 {
    math::DetMath::canonicalize_f32(i128_um_to_meters_f64(delta_um) as f32)
}

/// 64-meter spatial streaming / AOI partition identifier derived from [`WorldPos`].
#[repr(transparent)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct CellId(pub IVec3);

impl Ord for CellId {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        (self.0.x, self.0.y, self.0.z).cmp(&(other.0.x, other.0.y, other.0.z))
    }
}

impl PartialOrd for CellId {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl CellId {
    /// Origin cell `(0, 0, 0)`.
    pub const ZERO: Self = Self(IVec3::ZERO);

    /// Constructs a [`CellId`] from 32-bit cell indices.
    #[inline]
    pub const fn new(cx: i32, cy: i32, cz: i32) -> Self {
        Self(IVec3::new(cx, cy, cz))
    }

    /// Returns the authoritative minimum-corner [`WorldPos`] of this 64-meter cell.
    ///
    /// Guaranteed overflow-free because `|i32::MIN| * 64_000_000 == 1.374e17 << i64::MAX`.
    #[inline]
    pub const fn origin_world_pos(self) -> WorldPos {
        WorldPos(I64Vec3::new(
            (self.0.x as i64) * CELL_SIZE_MICROMETERS,
            (self.0.y as i64) * CELL_SIZE_MICROMETERS,
            (self.0.z as i64) * CELL_SIZE_MICROMETERS,
        ))
    }

    /// Chebyshev cell-grid distance (`max(|dx|, |dy|, |dz|)`) for deterministic AOI ring checks.
    #[inline]
    pub const fn chebyshev_distance(self, other: Self) -> u32 {
        let dx = (self.0.x as i64 - other.0.x as i64).unsigned_abs() as u32;
        let dy = (self.0.y as i64 - other.0.y as i64).unsigned_abs() as u32;
        let dz = (self.0.z as i64 - other.0.z as i64).unsigned_abs() as u32;
        let max_xy = if dx > dy { dx } else { dy };
        if max_xy > dz {
            max_xy
        } else {
            dz
        }
    }
}

/// Authoritative deterministic simulation tick counter (replaces `Instant` / `SystemTime`).
#[repr(transparent)]
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Pod,
    Zeroable,
    Serialize,
    Deserialize,
)]
pub struct Tick(pub u64);

impl Tick {
    /// Initial simulation tick `0`.
    pub const GENESIS: Self = Self(0);

    /// Checked advance by `+1` tick.
    #[inline]
    pub const fn next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked advance by `delta` ticks.
    #[inline]
    pub const fn advance(self, delta: u64) -> Option<Self> {
        match self.0.checked_add(delta) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Elapsed ticks since `earlier` (`None` if `earlier > self`).
    #[inline]
    pub const fn ticks_since(self, earlier: Self) -> Option<u64> {
        self.0.checked_sub(earlier.0)
    }

    /// Deterministic logical elapsed time in seconds at a fixed integer tick rate.
    #[inline]
    pub fn elapsed_seconds_f64(self, tick_rate_hz: u32) -> f64 {
        assert!(tick_rate_hz > 0, "tick_rate_hz must be non-zero");
        math::DetMath::canonicalize_f64((self.0 as f64) / f64::from(tick_rate_hz))
    }
}

/// Cross-platform bit-deterministic software math wrapper backed by pure-Rust `libm`.
///
/// All outputs normalize `-0.0` to `+0.0` and canonicalize quiet NaN bit payloads so
/// BLAKE3 state digests match bit-for-bit across ARM64, x86_64, and `wasm32-unknown-unknown`.
pub mod math {
    /// Canonical quiet NaN bit representation for `f32`.
    pub const CANONICAL_NAN_BITS_F32: u32 = 0x7fc0_0000;

    /// Canonical quiet NaN bit representation for `f64`.
    pub const CANONICAL_NAN_BITS_F64: u64 = 0x7ff8_0000_0000_0000;

    /// Namespace struct for L1 bit-deterministic software transcendental & float operations.
    pub struct DetMath;

    impl DetMath {
        /// Normalizes `-0.0` to `+0.0` and collapses arbitrary NaN payloads to canonical quiet NaN.
        #[inline]
        pub fn canonicalize_f32(v: f32) -> f32 {
            if v.is_nan() {
                f32::from_bits(CANONICAL_NAN_BITS_F32)
            } else if v == 0.0 {
                0.0
            } else {
                v
            }
        }

        /// Normalizes `-0.0` to `+0.0` and collapses arbitrary NaN payloads to canonical quiet NaN.
        #[inline]
        pub fn canonicalize_f64(v: f64) -> f64 {
            if v.is_nan() {
                f64::from_bits(CANONICAL_NAN_BITS_F64)
            } else if v == 0.0 {
                0.0
            } else {
                v
            }
        }

        #[inline]
        pub fn sin_f32(rad: f32) -> f32 {
            Self::canonicalize_f32(libm::sinf(rad))
        }

        #[inline]
        pub fn cos_f32(rad: f32) -> f32 {
            Self::canonicalize_f32(libm::cosf(rad))
        }

        #[inline]
        pub fn sin_cos_f32(rad: f32) -> (f32, f32) {
            let (s, c) = libm::sincosf(rad);
            (Self::canonicalize_f32(s), Self::canonicalize_f32(c))
        }

        #[inline]
        pub fn tan_f32(rad: f32) -> f32 {
            Self::canonicalize_f32(libm::tanf(rad))
        }

        #[inline]
        pub fn asin_f32(x: f32) -> f32 {
            Self::canonicalize_f32(libm::asinf(x))
        }

        #[inline]
        pub fn acos_f32(x: f32) -> f32 {
            Self::canonicalize_f32(libm::acosf(x))
        }

        #[inline]
        pub fn atan_f32(x: f32) -> f32 {
            Self::canonicalize_f32(libm::atanf(x))
        }

        #[inline]
        pub fn atan2_f32(y: f32, x: f32) -> f32 {
            Self::canonicalize_f32(libm::atan2f(y, x))
        }

        #[inline]
        pub fn exp_f32(x: f32) -> f32 {
            Self::canonicalize_f32(libm::expf(x))
        }

        #[inline]
        pub fn ln_f32(x: f32) -> f32 {
            Self::canonicalize_f32(libm::logf(x))
        }

        #[inline]
        pub fn pow_f32(base: f32, exp: f32) -> f32 {
            Self::canonicalize_f32(libm::powf(base, exp))
        }

        #[inline]
        pub fn sqrt_f32(x: f32) -> f32 {
            Self::canonicalize_f32(libm::sqrtf(x))
        }

        #[inline]
        pub fn sin_f64(rad: f64) -> f64 {
            Self::canonicalize_f64(libm::sin(rad))
        }

        #[inline]
        pub fn cos_f64(rad: f64) -> f64 {
            Self::canonicalize_f64(libm::cos(rad))
        }

        #[inline]
        pub fn sin_cos_f64(rad: f64) -> (f64, f64) {
            let (s, c) = libm::sincos(rad);
            (Self::canonicalize_f64(s), Self::canonicalize_f64(c))
        }

        #[inline]
        pub fn tan_f64(rad: f64) -> f64 {
            Self::canonicalize_f64(libm::tan(rad))
        }

        #[inline]
        pub fn asin_f64(x: f64) -> f64 {
            Self::canonicalize_f64(libm::asin(x))
        }

        #[inline]
        pub fn acos_f64(x: f64) -> f64 {
            Self::canonicalize_f64(libm::acos(x))
        }

        #[inline]
        pub fn atan_f64(x: f64) -> f64 {
            Self::canonicalize_f64(libm::atan(x))
        }

        #[inline]
        pub fn atan2_f64(y: f64, x: f64) -> f64 {
            Self::canonicalize_f64(libm::atan2(y, x))
        }

        #[inline]
        pub fn exp_f64(x: f64) -> f64 {
            Self::canonicalize_f64(libm::exp(x))
        }

        #[inline]
        pub fn ln_f64(x: f64) -> f64 {
            Self::canonicalize_f64(libm::log(x))
        }

        #[inline]
        pub fn pow_f64(base: f64, exp: f64) -> f64 {
            Self::canonicalize_f64(libm::pow(base, exp))
        }

        #[inline]
        pub fn sqrt_f64(x: f64) -> f64 {
            Self::canonicalize_f64(libm::sqrt(x))
        }

        #[inline]
        pub fn round_f32(x: f32) -> f32 {
            Self::canonicalize_f32(libm::roundf(x))
        }

        #[inline]
        pub fn round_f64(x: f64) -> f64 {
            Self::canonicalize_f64(libm::round(x))
        }

        #[inline]
        pub fn floor_f64(x: f64) -> f64 {
            Self::canonicalize_f64(libm::floor(x))
        }

        #[inline]
        pub fn ceil_f64(x: f64) -> f64 {
            Self::canonicalize_f64(libm::ceil(x))
        }

        /// Non-FMA split linear interpolation `a + t * (b - a)`.
        #[inline]
        pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
            let diff = b - a;
            let scaled = t * diff;
            Self::canonicalize_f32(a + scaled)
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// L0 Kani Proof (<2.5s): Pure-integer Euclidean cell decomposition & lossless reconstruction.
    #[kani::proof]
    fn prove_cell_decomposition_lossless() {
        let x: i64 = kani::any();
        let y: i64 = kani::any();
        let z: i64 = kani::any();

        // Bound within ±10^7 km (well within i32 CellId range) so try_cell_id succeeds.
        const BOUND_UM: i64 = 10_000_000 * 1_000 * MICROMETERS_PER_METER;
        kani::assume((-BOUND_UM..=BOUND_UM).contains(&x));
        kani::assume((-BOUND_UM..=BOUND_UM).contains(&y));
        kani::assume((-BOUND_UM..=BOUND_UM).contains(&z));

        let pos = WorldPos::from_micrometers(x, y, z);
        let cell = pos
            .try_cell_id()
            .expect("bounded coordinate fits in CellId");
        let offset = pos.cell_local_offset_um();

        assert!(offset.x >= 0 && offset.x < CELL_SIZE_MICROMETERS);
        assert!(offset.y >= 0 && offset.y < CELL_SIZE_MICROMETERS);
        assert!(offset.z >= 0 && offset.z < CELL_SIZE_MICROMETERS);
        assert_eq!(cell.origin_world_pos().0 + offset, pos.0);
    }

    /// L0 Kani Proof (<2.5s): i128 camera-relative delta and Manhattan distance never overflow for ANY i64 inputs.
    #[kani::proof]
    fn prove_i128_delta_never_overflows() {
        let ax: i64 = kani::any();
        let ay: i64 = kani::any();
        let az: i64 = kani::any();
        let bx: i64 = kani::any();
        let by: i64 = kani::any();
        let bz: i64 = kani::any();

        let a = WorldPos::from_micrometers(ax, ay, az);
        let b = WorldPos::from_micrometers(bx, by, bz);

        let [dx, dy, dz] = a.delta_um_i128(b);
        let [ndx, ndy, ndz] = b.delta_um_i128(a);
        assert_eq!(dx, -ndx);
        assert_eq!(dy, -ndy);
        assert_eq!(dz, -ndz);
        assert_eq!(a.manhattan_distance_um(b), b.manhattan_distance_um(a));
    }

    /// L0 Kani Proof (<2.5s): Monotonic Tick advancement contract.
    #[kani::proof]
    fn prove_tick_advance_monotonic() {
        let t: u64 = kani::any();
        let d: u64 = kani::any();
        let tick = Tick(t);
        if let Some(advanced) = tick.advance(d) {
            assert!(advanced >= tick);
            assert_eq!(advanced.ticks_since(tick), Some(d));
        }
    }

    /// L0 Kani Proof (<2.5s): Pure-integer translation inverse law.
    #[kani::proof]
    fn prove_checked_translate_inverse() {
        let px: i64 = kani::any();
        let py: i64 = kani::any();
        let pz: i64 = kani::any();
        let dx: i64 = kani::any();
        let dy: i64 = kani::any();
        let dz: i64 = kani::any();

        kani::assume(dx != i64::MIN && dy != i64::MIN && dz != i64::MIN);

        let pos = WorldPos::from_micrometers(px, py, pz);
        let delta = I64Vec3::new(dx, dy, dz);
        if let Some(next) = pos.checked_translate(delta) {
            assert_eq!(next.checked_translate(-delta), Some(pos));
        }
    }

    /// L0 Kani Proof (<2.5s): Chebyshev CellId distance metric axioms.
    #[kani::proof]
    fn prove_cell_chebyshev_metric_axioms() {
        let ax: i32 = kani::any();
        let ay: i32 = kani::any();
        let az: i32 = kani::any();
        let bx: i32 = kani::any();
        let by: i32 = kani::any();
        let bz: i32 = kani::any();

        const CELL_BOUND: i32 = 1_000_000;
        kani::assume((-CELL_BOUND..=CELL_BOUND).contains(&ax));
        kani::assume((-CELL_BOUND..=CELL_BOUND).contains(&ay));
        kani::assume((-CELL_BOUND..=CELL_BOUND).contains(&az));
        kani::assume((-CELL_BOUND..=CELL_BOUND).contains(&bx));
        kani::assume((-CELL_BOUND..=CELL_BOUND).contains(&by));
        kani::assume((-CELL_BOUND..=CELL_BOUND).contains(&bz));

        let a = CellId::new(ax, ay, az);
        let b = CellId::new(bx, by, bz);
        assert_eq!(a.chebyshev_distance(a), 0);
        assert_eq!(a.chebyshev_distance(b), b.chebyshev_distance(a));
    }
}

#[cfg(test)]
mod tests {
    use super::math::{DetMath, CANONICAL_NAN_BITS_F32};
    use super::*;

    #[test]
    fn right_handed_y_up_neg_z_forward_convention() {
        let right = WorldPos::UNIT_RIGHT_1M.camera_relative_meters_f32(WorldPos::ZERO);
        let up = WorldPos::UNIT_UP_1M.camera_relative_meters_f32(WorldPos::ZERO);
        let forward = WorldPos::UNIT_FORWARD_1M.camera_relative_meters_f32(WorldPos::ZERO);

        assert_eq!(right, Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(up, Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(forward, Vec3::new(0.0, 0.0, -1.0));
        // Right-handed cross product: Right (+X) × Up (+Y) = +Z = -Forward
        assert_eq!(right.cross(up), -forward);
    }

    #[test]
    fn euclidean_cell_partition_across_zero_and_negative_boundaries() {
        // -1 μm must map to cell -1 with local offset 63_999_999 μm (NOT cell 0!).
        let neg_one_um = WorldPos::from_micrometers(-1, 0, -64_000_000);
        let cell = neg_one_um.try_cell_id().expect("valid cell");
        assert_eq!(cell, CellId::new(-1, 0, -1));

        let local = neg_one_um.cell_local_offset_um();
        assert_eq!(local, I64Vec3::new(63_999_999, 0, 0));
        assert_eq!(cell.origin_world_pos().0 + local, neg_one_um.0);

        // Exact positive cell boundary 64_000_000 μm maps to cell +1 with local offset 0.
        let pos_boundary = WorldPos::from_micrometers(CELL_SIZE_MICROMETERS, 125, -64_000_001);
        let pos_cell = pos_boundary.try_cell_id().expect("valid cell");
        assert_eq!(pos_cell, CellId::new(1, 0, -2));
        assert_eq!(
            pos_cell.origin_world_pos().0 + pos_boundary.cell_local_offset_um(),
            pos_boundary.0
        );
    }

    #[test]
    fn camera_relative_f32_eliminates_large_world_jitter_and_i64_overflow() {
        // Two objects 5,000 km away from origin, separated by 250 μm (0.25 mm)
        let base_5000_km_um: i64 = 5_000_000 * MICROMETERS_PER_METER;
        let camera = WorldPos::from_micrometers(base_5000_km_um, 1_700_000, -base_5000_km_um);
        let sights = WorldPos::from_micrometers(
            base_5000_km_um + 250,
            1_700_000 - 500,
            -base_5000_km_um - 100_000, // 10 cm in front of camera (-Z)
        );

        let rel = sights.camera_relative_meters_f32(camera);
        assert!((rel.x - 0.000_25_f32).abs() < 1e-8);
        assert!((rel.y - (-0.000_5_f32)).abs() < 1e-8);
        assert!((rel.z - (-0.1_f32)).abs() < 1e-7);

        // Extreme opposite ends of i64 universe must never panic or overflow i128 subtraction.
        let max_pos = WorldPos::from_micrometers(i64::MAX, i64::MIN, i64::MAX);
        let min_pos = WorldPos::from_micrometers(i64::MIN, i64::MAX, i64::MIN);
        let dist = max_pos.manhattan_distance_um(min_pos);
        assert_eq!(dist, 3 * (u64::MAX as u128));
        let extreme_rel = max_pos.camera_relative_meters_f32(min_pos);
        assert!(extreme_rel.x.is_finite());
        assert!(extreme_rel.y.is_finite());
    }

    #[test]
    fn tick_and_deterministic_software_math() {
        let t0 = Tick::GENESIS;
        let t30 = t0.advance(30).expect("advance 30 ticks");
        assert_eq!(t30, Tick(30));
        assert_eq!(t30.ticks_since(t0), Some(30));
        assert_eq!(t0.ticks_since(t30), None);
        assert_eq!(Tick(u64::MAX).next(), None);
        assert_eq!(t30.elapsed_seconds_f64(60), 0.5);

        // Negative zero & NaN payload canonicalization
        assert_eq!(
            DetMath::canonicalize_f32(-0.0_f32).to_bits(),
            0.0_f32.to_bits()
        );
        let custom_nan = f32::from_bits(0x7fc0_1234);
        assert_eq!(
            DetMath::canonicalize_f32(custom_nan).to_bits(),
            CANONICAL_NAN_BITS_F32
        );

        // Software libm trigonometric sanity
        let (s, c) = DetMath::sin_cos_f32(0.75);
        let norm_sq = s * s + c * c;
        assert!((norm_sq - 1.0).abs() < 1e-6);

        // Software libm rounding helpers canonicalize -0.0
        assert_eq!(DetMath::round_f32(-0.1_f32).to_bits(), 0);
        assert_eq!(DetMath::round_f64(-0.1_f64).to_bits(), 0);
        assert_eq!(DetMath::floor_f64(-1.2_f64), -2.0);
        assert_eq!(DetMath::ceil_f64(-1.2_f64), -1.0);
    }

    #[test]
    fn camera_relative_transform_matches_cardinal_yaw_and_pitch_convention() {
        let origin = WorldPos::from_meters_i64(1_000, 0, -2_000).unwrap();
        let pos = WorldPos::from_meters_i64(1_003, 2, -2_005).unwrap();

        let mat_identity = pos.camera_relative_transform_f32(origin, 0, 0);
        let fwd_zero = mat_identity.transform_vector3(Vec3::new(0.0, 0.0, -1.0));
        assert!((fwd_zero - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6);
        assert_eq!(mat_identity.w_axis, Vec4::new(3.0, 2.0, -5.0, 1.0));

        // +pi/2 yaw rotates forward (-Z) to West (-X)
        let mat_west = pos.camera_relative_transform_f32(origin, 1_570_796, 0);
        let fwd_west = mat_west.transform_vector3(Vec3::new(0.0, 0.0, -1.0));
        assert!((fwd_west - Vec3::new(-1.0, 0.0, 0.0)).length() < 1e-5);

        // -pi/2 yaw rotates forward (-Z) to East (+X)
        let mat_east = pos.camera_relative_transform_f32(origin, -1_570_796, 0);
        let fwd_east = mat_east.transform_vector3(Vec3::new(0.0, 0.0, -1.0));
        assert!((fwd_east - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);

        // +pi/2 pitch rotates forward (-Z) to Up (+Y)
        let mat_up = pos.camera_relative_transform_f32(origin, 0, 1_570_796);
        let fwd_up = mat_up.transform_vector3(Vec3::new(0.0, 0.0, -1.0));
        assert!((fwd_up - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn from_region_relative_meters_f64_rejects_invalid_inputs() {
        assert!(WorldPos::from_region_relative_meters_f64(
            WorldPos::ZERO,
            DVec3::new(f64::NAN, 0.0, 0.0)
        )
        .is_none());
        assert!(WorldPos::from_region_relative_meters_f64(
            WorldPos::ZERO,
            DVec3::new(f64::INFINITY, 0.0, 0.0)
        )
        .is_none());
        assert!(WorldPos::from_region_relative_meters_f64(
            WorldPos::ZERO,
            DVec3::new(1.0e13, 0.0, 0.0)
        )
        .is_none());
        assert!(WorldPos::from_region_relative_meters_f64(
            WorldPos::from_micrometers(i64::MAX - 500, 0, 0),
            DVec3::new(1.0, 0.0, 0.0)
        )
        .is_none());
    }

    proptest::proptest! {
        #[test]
        fn prop_cell_partition_lossless(
            x in -10_000_000_000_000_000_i64..=10_000_000_000_000_000_i64,
            y in -10_000_000_000_000_000_i64..=10_000_000_000_000_000_i64,
            z in -10_000_000_000_000_000_i64..=10_000_000_000_000_000_i64,
        ) {
            let pos = WorldPos::from_micrometers(x, y, z);
            let cell = pos.try_cell_id().expect("bounded coordinate fits in CellId");
            let offset = pos.cell_local_offset_um();
            proptest::prop_assert!(offset.x >= 0 && offset.x < CELL_SIZE_MICROMETERS);
            proptest::prop_assert!(offset.y >= 0 && offset.y < CELL_SIZE_MICROMETERS);
            proptest::prop_assert!(offset.z >= 0 && offset.z < CELL_SIZE_MICROMETERS);
            proptest::prop_assert_eq!(cell.origin_world_pos().0 + offset, pos.0);
        }

        #[test]
        fn prop_i128_delta_antisymmetric_and_overflow_free(
            ax in i64::MIN..=i64::MAX,
            ay in i64::MIN..=i64::MAX,
            az in i64::MIN..=i64::MAX,
            bx in i64::MIN..=i64::MAX,
            by in i64::MIN..=i64::MAX,
            bz in i64::MIN..=i64::MAX,
        ) {
            let a = WorldPos::from_micrometers(ax, ay, az);
            let b = WorldPos::from_micrometers(bx, by, bz);
            let [dx, dy, dz] = a.delta_um_i128(b);
            let [ndx, ndy, ndz] = b.delta_um_i128(a);
            proptest::prop_assert_eq!(dx, -ndx);
            proptest::prop_assert_eq!(dy, -ndy);
            proptest::prop_assert_eq!(dz, -ndz);
            proptest::prop_assert_eq!(a.manhattan_distance_um(b), b.manhattan_distance_um(a));
        }

        #[test]
        fn prop_large_world_camera_relative_f32_precision(
            bx_m in -5_000_000_i64..=5_000_000_i64,
            by_m in -5_000_000_i64..=5_000_000_i64,
            bz_m in -5_000_000_i64..=5_000_000_i64,
            ox_um in -10_000_000_i64..=10_000_000_i64,
            oy_um in -10_000_000_i64..=10_000_000_i64,
            oz_um in -10_000_000_i64..=10_000_000_i64,
        ) {
            let cam = WorldPos::from_meters_i64(bx_m, by_m, bz_m).unwrap();
            let obj = cam.checked_translate(I64Vec3::new(ox_um, oy_um, oz_um)).unwrap();
            let rel = obj.camera_relative_meters_f32(cam);
            let ex = (ox_um as f64 / 1_000_000.0) as f32;
            let ey = (oy_um as f64 / 1_000_000.0) as f32;
            let ez = (oz_um as f64 / 1_000_000.0) as f32;
            proptest::prop_assert!((rel.x - ex).abs() < 1e-5_f32);
            proptest::prop_assert!((rel.y - ey).abs() < 1e-5_f32);
            proptest::prop_assert!((rel.z - ez).abs() < 1e-5_f32);
        }

        #[test]
        fn prop_region_relative_f64_roundtrip(
            cx in -10_000_i32..=10_000_i32,
            cy in -10_000_i32..=10_000_i32,
            cz in -10_000_i32..=10_000_i32,
            ox_um in -1_000_000_000_i64..=1_000_000_000_i64,
            oy_um in -1_000_000_000_i64..=1_000_000_000_i64,
            oz_um in -1_000_000_000_i64..=1_000_000_000_i64,
        ) {
            let origin = CellId::new(cx, cy, cz).origin_world_pos();
            let pos = origin.checked_translate(I64Vec3::new(ox_um, oy_um, oz_um)).unwrap();
            let local = pos.region_relative_meters_f64(origin);
            let back = WorldPos::from_region_relative_meters_f64(origin, local).unwrap();
            proptest::prop_assert!((back.0.x - pos.0.x).abs() <= 1);
            proptest::prop_assert!((back.0.y - pos.0.y).abs() <= 1);
            proptest::prop_assert!((back.0.z - pos.0.z).abs() <= 1);
        }

        #[test]
        fn prop_camera_relative_mat4_orthonormal(
            cx_m in -1_000_i64..=1_000_i64,
            cy_m in -1_000_i64..=1_000_i64,
            cz_m in -1_000_i64..=1_000_i64,
            dx_um in -500_000_000_i64..=500_000_000_i64,
            dy_um in -500_000_000_i64..=500_000_000_i64,
            dz_um in -500_000_000_i64..=500_000_000_i64,
            yaw in -3_141_593_i32..=3_141_593_i32,
            pitch in -3_141_593_i32..=3_141_593_i32,
        ) {
            let cam = WorldPos::from_meters_i64(cx_m, cy_m, cz_m).unwrap();
            let pos = cam.checked_translate(I64Vec3::new(dx_um, dy_um, dz_um)).unwrap();
            let t = pos.camera_relative_meters_f32(cam);
            let m = pos.camera_relative_transform_f32(cam, yaw, pitch);
            let r = glam::Mat3::from_mat4(m);
            let rt_r = r.transpose() * r;

            proptest::prop_assert!((r.determinant() - 1.0_f32).abs() < 1e-5_f32);
            proptest::prop_assert!((rt_r.x_axis - Vec3::X).length() < 1e-5_f32);
            proptest::prop_assert!((rt_r.y_axis - Vec3::Y).length() < 1e-5_f32);
            proptest::prop_assert!((rt_r.z_axis - Vec3::Z).length() < 1e-5_f32);
            proptest::prop_assert_eq!(m.w_axis, Vec4::new(t.x, t.y, t.z, 1.0));
        }
    }
}
