//! Self-contained, zero-import `wasm32-unknown-unknown` playable web runtime guest.
//!
//! Exports a flat scalar C-ABI driving three real Nomos Engine v2.0 simulation kernels with
//! **zero** host imports (instantiates cleanly with `{}` in Chrome, Safari, and Node.js V8):
//! - **A. Live Playable *《清河寨：1122》* Mission 01** (`cartridge_tactical_stealth::mission::Mission01Session`)
//! - **B. 5,000 km LWC 10 cm Close-Up FPS Rifle Inspection** (`cartridge_fps_showcase::weapon_inspect::FpsWeaponInspectionRig`)
//! - **C. 1,000-Tick `oxijolt` Cross-Platform Determinism Parity** (`nomos_physics::parity::run_1000_tick_parity_scenario`)
//!
//! Only the `#[no_mangle] pub extern "C"` export attributes carry `#[allow(unsafe_code)]`;
//! there are zero `unsafe` blocks and zero raw pointer dereferences anywhere in this crate.

use std::sync::Mutex;

use cartridge_fps_showcase::weapon_inspect::{
    FpsWeaponInspectionRig, WeaponInspectFrame, CHARGING_HANDLE_MAX_TRAVEL_UM,
};
use cartridge_tactical_stealth::mission::{Mission01Session, SentryRuntimeState};
use cartridge_tactical_stealth::vision::is_line_of_sight_occluded;
use cartridge_tactical_stealth::SentryVisionInterlock;
use nomos_core::{math::DetMath, WorldPos};
use nomos_ecs::SimTransform;
use nomos_input::QuantizedInputFrame;
use nomos_physics::parity::{run_1000_tick_parity_scenario, ParityReport};

/// Binary search iterations for ray-vs-occluder clipping (`18 m / 2^20 < 0.02 mm` precision).
const RAY_CLIP_BINARY_SEARCH_ITERS: u32 = 20;

struct M01Runtime {
    session: Mission01Session,
    cached_blake3: Option<[u8; 32]>,
}

impl M01Runtime {
    fn new() -> Self {
        Self {
            session: Mission01Session::new(),
            cached_blake3: None,
        }
    }

    fn sim_blake3(&mut self) -> [u8; 32] {
        if let Some(digest) = self.cached_blake3 {
            digest
        } else {
            let digest = self.session.sim.state_hash_blake3();
            self.cached_blake3 = Some(digest);
            digest
        }
    }
}

struct FpsRuntime {
    rig: FpsWeaponInspectionRig,
    camera_rel_error_nm: u32,
    naive_f32_error_um: u32,
    bolt_depth_um: i32,
}

impl FpsRuntime {
    fn new() -> Option<Self> {
        let mut rig = FpsWeaponInspectionRig::new_at_5000km().ok()?;
        let frame = rig.step_inspection(0, 0, 0, 0, 0, 0).ok()?;
        let mut rt = Self {
            rig,
            camera_rel_error_nm: 0,
            naive_f32_error_um: 0,
            bolt_depth_um: 0,
        };
        rt.record_frame(&frame);
        Some(rt)
    }

    fn record_frame(&mut self, frame: &WeaponInspectFrame) {
        // 1 mm = 1_000_000 nm
        self.camera_rel_error_nm = DetMath::round_f64(frame.camera_relative_error_mm * 1_000_000.0)
            .clamp(0.0, f64::from(u32::MAX)) as u32;
        // 1 mm = 1_000 μm
        self.naive_f32_error_um = DetMath::round_f64(frame.naive_absolute_f32_error_mm * 1_000.0)
            .clamp(0.0, f64::from(u32::MAX)) as u32;
        // 1 mm = 1_000 μm
        self.bolt_depth_um = DetMath::round_f64(frame.charging_handle_depth_mm * 1_000.0)
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    }

    fn step(&mut self, bolt_pull_um: i32, orbit_yaw_urad: i32) -> bool {
        let clamped_travel = i64::from(bolt_pull_um).clamp(0, CHARGING_HANDLE_MAX_TRAVEL_UM);
        let phase_tag = if clamped_travel >= CHARGING_HANDLE_MAX_TRAVEL_UM {
            2
        } else if clamped_travel > 0 {
            1
        } else {
            0
        };
        let selector_mdeg = if clamped_travel > 0 { 45_000 } else { 0 };
        let Ok(frame) =
            self.rig
                .step_inspection(orbit_yaw_urad, 0, clamped_travel, 0, selector_mdeg, phase_tag)
        else {
            return false;
        };
        self.record_frame(&frame);
        true
    }
}

static M01_STATE: Mutex<Option<M01Runtime>> = Mutex::new(None);
static FPS_STATE: Mutex<Option<FpsRuntime>> = Mutex::new(None);
static PARITY_STATE: Mutex<Option<ParityReport>> = Mutex::new(None);

#[inline]
fn world_pos_axis(pos: WorldPos, axis: u32) -> i64 {
    match axis {
        0 => pos.0.x,
        1 => pos.0.y,
        2 => pos.0.z,
        _ => i64::MIN,
    }
}

// ============================================================================
// A. Live Playable 《清河寨：1122》 Mission 01 (Mission01Session)
// ============================================================================

/// Creates a fresh `Mission01Session::new()` and returns the active Jin sentry count (`3`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_init() -> u32 {
    let rt = M01Runtime::new();
    let count = rt.session.sentry_entities.len() as u32;
    if let Ok(mut guard) = M01_STATE.lock() {
        *guard = Some(rt);
        count
    } else {
        0
    }
}

/// Resets Mission 01 back to tick 0 with full conserved 30/30 ammo, returning sentry count (`3`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_reset() -> u32 {
    nomos_m01_init()
}

/// Steps one authoritative Mission 01 tick from quantized player controls.
///
/// Returns `1` on success, `0` on conservation/mutex error.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_step(
    move_x_permille: i32,
    move_z_permille: i32,
    aim_yaw_delta_urad: i32,
    buttons_mask: u32,
) -> u32 {
    let Ok(mut guard) = M01_STATE.lock() else {
        return 0;
    };
    let rt = guard.get_or_insert_with(M01Runtime::new);
    let frame = QuantizedInputFrame {
        tick: rt.session.sim.tick(),
        move_x_permille: move_x_permille.clamp(-1000, 1000) as i16,
        move_z_permille: move_z_permille.clamp(-1000, 1000) as i16,
        aim_yaw_delta_micro_rad: aim_yaw_delta_urad,
        aim_pitch_delta_micro_rad: 0,
        action_buttons_mask: buttons_mask,
    };
    rt.cached_blake3 = None;
    match rt.session.step_frame(frame) {
        Ok(()) => 1,
        Err(_) => 0,
    }
}

/// Returns the current authoritative simulation tick (`session.sim.tick().0`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_tick() -> u64 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    guard.as_ref().map_or(0, |rt| rt.session.sim.tick().0)
}

/// Returns `vanguard_scout` authoritative world position component in micrometers (`0=x, 1=y, 2=z`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_scout_pos_um(axis: u32) -> i64 {
    let Ok(guard) = M01_STATE.lock() else {
        return i64::MIN;
    };
    let Some(rt) = guard.as_ref() else {
        return i64::MIN;
    };
    world_pos_axis(rt.session.scout_transform().position, axis)
}

/// Returns `vanguard_scout` yaw orientation in microradians (`0` = `-Z` Forward).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_scout_yaw_urad() -> i32 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    guard
        .as_ref()
        .map_or(0, |rt| rt.session.scout_transform().yaw_micro_rad)
}

/// Returns packed `vanguard_scout` status flags:
/// - bit `0`: `crouched`
/// - bit `1`: `objective_complete`
/// - bits `2..=3`: `alert_state_code` (`0=Unaware, 1=Suspicious, 2=Alarmed`)
/// - bit `4`: `alive`
/// - bit `5`: `cutaway_active` (`session.active_cutaway_floor > 0`)
/// - bits `8..=15`: `sentries_neutralized`
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_scout_flags() -> u32 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    let Some(rt) = guard.as_ref() else {
        return 0;
    };
    let st = rt.session.scout_state();
    let crouched = u32::from(st.crouched != 0);
    let objective = u32::from(st.objective_complete != 0) << 1;
    let alert_code = (u32::from(st.alert_state_code) & 0x3) << 2;
    let alive = u32::from(st.alive != 0) << 4;
    let cutaway = u32::from(rt.session.active_cutaway_floor > 0) << 5;
    let neutralized = (u32::from(st.sentries_neutralized) & 0xFF) << 8;
    crouched | objective | alert_code | alive | cutaway | neutralized
}

/// Returns current remaining modern rifle rounds (`0..=30`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_ammo_current() -> u32 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    guard
        .as_ref()
        .map_or(0, |rt| rt.session.scout_ammo().current_rounds)
}

/// Returns immutable initial expedition supply ceiling (`30`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_ammo_max() -> u32 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    guard
        .as_ref()
        .map_or(0, |rt| rt.session.scout_ammo().initial_supply_cap)
}

/// Returns current peak garrison alertness in permille (`0..=1000`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_max_alertness() -> u32 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    guard
        .as_ref()
        .map_or(0, |rt| rt.session.scout_state().max_alertness_permille)
}

/// Returns the number of Jin sentries in Mission 01 (`3`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_sentry_count() -> u32 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    guard
        .as_ref()
        .map_or(0, |rt| rt.session.sentry_entities.len() as u32)
}

/// Returns sentry `idx` authoritative world position component in micrometers (`0=x, 1=y, 2=z`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_sentry_pos_um(idx: u32, axis: u32) -> i64 {
    let Ok(guard) = M01_STATE.lock() else {
        return i64::MIN;
    };
    let Some(rt) = guard.as_ref() else {
        return i64::MIN;
    };
    let Some(&ent) = rt.session.sentry_entities.get(idx as usize) else {
        return i64::MIN;
    };
    let Some(tf) = rt.session.sim.get_component::<SimTransform>(ent) else {
        return i64::MIN;
    };
    world_pos_axis(tf.position, axis)
}

/// Returns sentry `idx` yaw orientation in microradians.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_sentry_yaw_urad(idx: u32) -> i32 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    let Some(rt) = guard.as_ref() else {
        return 0;
    };
    let Some(&ent) = rt.session.sentry_entities.get(idx as usize) else {
        return 0;
    };
    rt.session
        .sim
        .get_component::<SimTransform>(ent)
        .map_or(0, |tf| tf.yaw_micro_rad)
}

/// Returns packed sentry `idx` runtime status:
/// - bit `0`: `alive`
/// - bits `1..=2`: `alert_state_code`
/// - bits `16..=31`: `alertness_permille` (`0..=1000`)
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_sentry_state(idx: u32) -> u32 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    let Some(rt) = guard.as_ref() else {
        return 0;
    };
    let Some(&ent) = rt.session.sentry_entities.get(idx as usize) else {
        return 0;
    };
    let Some(st) = rt.session.sim.get_component::<SentryRuntimeState>(ent) else {
        return 0;
    };
    let alive = u32::from(st.alive != 0);
    let alert_code = (u32::from(st.alert_state_code) & 0x3) << 1;
    let alertness = (st.alertness_permille & 0xFFFF) << 16;
    alive | alert_code | alertness
}

/// Returns sentry `idx` sight range in micrometers.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_sentry_vision_range_um(idx: u32) -> i64 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    let Some(rt) = guard.as_ref() else {
        return 0;
    };
    let Some(&ent) = rt.session.sentry_entities.get(idx as usize) else {
        return 0;
    };
    rt.session
        .sim
        .get_component::<SentryVisionInterlock>(ent)
        .map_or(0, |v| v.sight_range_um)
}

/// Returns sentry `idx` horizontal half-FOV in microradians.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_sentry_vision_half_fov_urad(idx: u32) -> i32 {
    let Ok(guard) = M01_STATE.lock() else {
        return 0;
    };
    let Some(rt) = guard.as_ref() else {
        return 0;
    };
    let Some(&ent) = rt.session.sentry_entities.get(idx as usize) else {
        return 0;
    };
    rt.session
        .sim
        .get_component::<SentryVisionInterlock>(ent)
        .map_or(0, |v| v.half_fov_micro_rad)
}

/// Binary-searches the unobstructed horizontal ray range in micrometers (`[0, max_range_um]`)
/// along `(dx = -sin(yaw), dz = -cos(yaw))` against `session.occluders` via `DetMath::sin_cos_f64`
/// and `is_line_of_sight_occluded`.
///
/// Automatically preserves elevated sentry platform height (e.g. `watchtower_archer` at `y = 6.5 m`)
/// when `(origin_x, origin_z)` matches an elevated sentry so rooftop vision cones are not
/// self-occluded by the tower directly underneath the sentry's boots.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_ray_clip_range_um(
    origin_x: i64,
    origin_z: i64,
    yaw_urad: i32,
    max_range_um: i64,
) -> i64 {
    if max_range_um <= 0 {
        return 0;
    }
    let Ok(mut guard) = M01_STATE.lock() else {
        return 0;
    };
    let rt = guard.get_or_insert_with(M01Runtime::new);

    // Match elevated sentry perch elevation (e.g. watchtower_archer at y = 6.5 m) so platform
    // exclusion in `is_line_of_sight_occluded` behaves identically to native Mission 01 cones.
    let mut origin_y = 0_i64;
    for &ent in &rt.session.sentry_entities {
        if let Some(tf) = rt.session.sim.get_component::<SimTransform>(ent) {
            if tf.position.0.y > 0
                && tf.position.0.x.abs_diff(origin_x) <= 1
                && tf.position.0.z.abs_diff(origin_z) <= 1
            {
                origin_y = tf.position.0.y;
                break;
            }
        }
    }

    let origin = WorldPos::from_micrometers(origin_x, origin_y, origin_z);
    let (sin_y, cos_y) = DetMath::sin_cos_f64(f64::from(yaw_urad) * 1e-6_f64);
    let occluders = &rt.session.occluders;

    let sample_end = |dist_um: i64| -> WorldPos {
        let d = dist_um as f64;
        let dx = DetMath::round_f64(-sin_y * d) as i64;
        let dz = DetMath::round_f64(-cos_y * d) as i64;
        WorldPos::from_micrometers(
            origin_x.saturating_add(dx),
            0,
            origin_z.saturating_add(dz),
        )
    };

    if !is_line_of_sight_occluded(origin, sample_end(max_range_um), occluders) {
        return max_range_um;
    }

    let mut lo = 0_i64;
    let mut hi = max_range_um;
    for _ in 0..RAY_CLIP_BINARY_SEARCH_ITERS {
        let mid = lo + (hi - lo) / 2;
        if is_line_of_sight_occluded(origin, sample_end(mid), occluders) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo
}

/// Returns byte `index` (`0..32`) of the cached authoritative `SimWorld::state_hash_blake3()`.
///
/// Returns `0xFFFF` if `index >= 32` or Mission 01 is uninitialized.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_m01_sim_blake3_byte(index: u32) -> u32 {
    let idx = index as usize;
    if idx >= 32 {
        return 0xFFFF;
    }
    let Ok(mut guard) = M01_STATE.lock() else {
        return 0xFFFF;
    };
    let Some(rt) = guard.as_mut() else {
        return 0xFFFF;
    };
    u32::from(rt.sim_blake3()[idx])
}

// ============================================================================
// B. Live 5,000 km LWC 10 cm Close-Up FPS Rifle Inspection
// ============================================================================

/// Initializes `FpsWeaponInspectionRig::new_at_5000km()` and evaluates initial telemetry.
///
/// Returns `1` on success, `0` on failure.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_fps_init() -> u32 {
    let Some(rt) = FpsRuntime::new() else {
        return 0;
    };
    if let Ok(mut guard) = FPS_STATE.lock() {
        *guard = Some(rt);
        1
    } else {
        0
    }
}

/// Evaluates camera-relative LWC transforms at 5,000 km for `bolt_pull_um` (`0..=78_000`)
/// and `orbit_yaw_urad`, updating cached precision & bolt-depth telemetry.
///
/// Lazily initializes the 5,000 km rig if `nomos_fps_init()` has not yet been called.
/// Returns `1` on success, `0` on error.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_fps_step(bolt_pull_um: i32, orbit_yaw_urad: i32) -> u32 {
    let Ok(mut guard) = FPS_STATE.lock() else {
        return 0;
    };
    if guard.is_none() {
        let Some(rt) = FpsRuntime::new() else {
            return 0;
        };
        *guard = Some(rt);
    }
    let Some(rt) = guard.as_mut() else {
        return 0;
    };
    u32::from(rt.step(bolt_pull_um, orbit_yaw_urad))
}

/// Returns exact camera-relative translation error in nanometers (`< 100_000` nm = `< 0.1 mm`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_fps_camera_rel_error_nm() -> u32 {
    let Ok(guard) = FPS_STATE.lock() else {
        return u32::MAX;
    };
    guard.as_ref().map_or(u32::MAX, |rt| rt.camera_rel_error_nm)
}

/// Returns naive absolute `WorldPos -> f32` quantization error in micrometers (`~209_000` μm).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_fps_naive_f32_error_um() -> u32 {
    let Ok(guard) = FPS_STATE.lock() else {
        return 0;
    };
    guard.as_ref().map_or(0, |rt| rt.naive_f32_error_um)
}

/// Returns charging-handle camera-relative forward depth in micrometers (`~100_000` μm = `10 cm`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_fps_bolt_depth_um() -> i32 {
    let Ok(guard) = FPS_STATE.lock() else {
        return 0;
    };
    guard.as_ref().map_or(0, |rt| rt.bolt_depth_um)
}

// ============================================================================
// C. Live 1,000-Tick oxijolt Parity (nomos_physics)
// ============================================================================

/// Executes the 1,000-tick `oxijolt` cross-platform parity scenario and caches the report.
///
/// Returns `1000` on success, `0` on failure.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_parity_run(seed_offset_m: i32) -> u32 {
    let Ok(report) = run_1000_tick_parity_scenario(seed_offset_m) else {
        return 0;
    };
    let ticks = report.ticks_simulated as u32;
    if let Ok(mut guard) = PARITY_STATE.lock() {
        *guard = Some(report);
        ticks
    } else {
        0
    }
}

/// Returns byte `index` (`0..32`) of parity BLAKE3 digest `which`:
/// `0 = sim_world`, `1 = physics_world`, `2 = combined_trajectory`.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_parity_digest_byte(which: u32, index: u32) -> u32 {
    let idx = index as usize;
    if idx >= 32 {
        return 0xFFFF;
    }
    let Ok(guard) = PARITY_STATE.lock() else {
        return 0xFFFF;
    };
    let Some(report) = guard.as_ref() else {
        return 0xFFFF;
    };
    let byte = match which {
        0 => report.sim_world_blake3[idx],
        1 => report.physics_world_blake3[idx],
        2 => report.combined_trajectory_blake3[idx],
        _ => return 0xFFFF,
    };
    u32::from(byte)
}

/// Returns final parity body position in micrometers (`which: 0=capsule, 1=crate`; `axis: 0=x, 1=y, 2=z`).
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_parity_pos_um(which: u32, axis: u32) -> i64 {
    let Ok(guard) = PARITY_STATE.lock() else {
        return i64::MIN;
    };
    let Some(report) = guard.as_ref() else {
        return i64::MIN;
    };
    let pos = match which {
        0 => report.capsule_final_pos,
        1 => report.crate_final_pos,
        _ => return i64::MIN,
    };
    world_pos_axis(pos, axis)
}

/// Returns total deterministic raycast hits accumulated during the 1,000-tick parity run.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_parity_raycast_hits() -> u32 {
    let Ok(guard) = PARITY_STATE.lock() else {
        return 0;
    };
    guard.as_ref().map_or(0, |r| r.raycast_hits_total)
}

#[cfg(test)]
mod tests {
    use cartridge_tactical_stealth::mission::input_bits;

    use super::*;

    static TEST_SERIAL: Mutex<()> = Mutex::new(());

    fn read_m01_blake3() -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let b = nomos_m01_sim_blake3_byte(i as u32);
            assert!(b <= 0xFF, "invalid digest byte {b} at index {i}");
            *slot = b as u8;
        }
        out
    }

    fn read_parity_blake3(which: u32) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let b = nomos_parity_digest_byte(which, i as u32);
            assert!(b <= 0xFF, "invalid parity digest byte {b} at index {i}");
            *slot = b as u8;
        }
        out
    }

    fn bytes_to_hex(bytes: &[u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for &b in bytes {
            use core::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn m01_c_abi_matches_direct_session_blake3_conserves_ammo_and_clips_perimeter_wall() {
        let _lock = TEST_SERIAL.lock().expect("serialize static ABI test");

        assert_eq!(nomos_m01_init(), 3);
        assert_eq!(nomos_m01_sentry_count(), 3);
        assert_eq!(nomos_m01_tick(), 0);
        assert_eq!(nomos_m01_ammo_current(), 30);
        assert_eq!(nomos_m01_ammo_max(), 30);
        assert_eq!(nomos_m01_max_alertness(), 0);
        assert_eq!(nomos_m01_sim_blake3_byte(32), 0xFFFF);

        let mut direct = Mission01Session::new();
        assert_eq!(read_m01_blake3(), direct.sim.state_hash_blake3());

        // Scripted multi-tick sequence: crouch toggle, move northwest, fire 1 conserved shot,
        // and toggle presentation-only roof cutaway.
        let steps: [(i32, i32, i32, u32); 6] = [
            (0, -1000, 0, input_bits::CROUCH_TOGGLE),
            (-1000, -1000, 0, 0),
            (-1000, -1000, 12_500, 0),
            (0, 0, 0, input_bits::FIRE_SUPPRESSED),
            (0, -500, 0, input_bits::ROOF_CUTAWAY_TOGGLE),
            (0, -500, 0, 0),
        ];

        for &(mx, mz, dyaw, buttons) in &steps {
            let direct_frame = QuantizedInputFrame {
                tick: direct.sim.tick(),
                move_x_permille: mx.clamp(-1000, 1000) as i16,
                move_z_permille: mz.clamp(-1000, 1000) as i16,
                aim_yaw_delta_micro_rad: dyaw,
                aim_pitch_delta_micro_rad: 0,
                action_buttons_mask: buttons,
            };
            direct.step_frame(direct_frame).expect("direct step");
            assert_eq!(nomos_m01_step(mx, mz, dyaw, buttons), 1);
            assert_eq!(read_m01_blake3(), direct.sim.state_hash_blake3());
        }

        // Exact tick, position, yaw, ammo conservation (30 -> 29), crouch & cutaway flags.
        assert_eq!(nomos_m01_tick(), steps.len() as u64);
        assert_eq!(nomos_m01_ammo_current(), 29);
        assert_eq!(nomos_m01_ammo_max(), 30);

        let tf = direct.scout_transform();
        assert_eq!(nomos_m01_scout_pos_um(0), tf.position.0.x);
        assert_eq!(nomos_m01_scout_pos_um(1), tf.position.0.y);
        assert_eq!(nomos_m01_scout_pos_um(2), tf.position.0.z);
        assert_eq!(nomos_m01_scout_pos_um(3), i64::MIN);
        assert_eq!(nomos_m01_scout_yaw_urad(), tf.yaw_micro_rad);

        let flags = nomos_m01_scout_flags();
        assert_eq!(flags & 1, 1, "bit 0 crouched must be set");
        assert_eq!((flags >> 4) & 1, 1, "bit 4 alive must be set");
        assert_eq!((flags >> 5) & 1, 1, "bit 5 cutaway_active must be set");

        // All 3 sentries match SimWorld transforms, runtime state, and vision specs.
        for idx in 0..3_u32 {
            let ent = direct.sentry_entities[idx as usize];
            let s_tf = direct.sim.get_component::<SimTransform>(ent).unwrap();
            let s_vis = direct
                .sim
                .get_component::<SentryVisionInterlock>(ent)
                .unwrap();
            let s_rt = direct.sim.get_component::<SentryRuntimeState>(ent).unwrap();

            assert_eq!(nomos_m01_sentry_pos_um(idx, 0), s_tf.position.0.x);
            assert_eq!(nomos_m01_sentry_pos_um(idx, 1), s_tf.position.0.y);
            assert_eq!(nomos_m01_sentry_pos_um(idx, 2), s_tf.position.0.z);
            assert_eq!(nomos_m01_sentry_yaw_urad(idx), s_tf.yaw_micro_rad);
            assert_eq!(nomos_m01_sentry_vision_range_um(idx), s_vis.sight_range_um);
            assert_eq!(
                nomos_m01_sentry_vision_half_fov_urad(idx),
                s_vis.half_fov_micro_rad
            );
            let st_bits = nomos_m01_sentry_state(idx);
            assert_eq!(st_bits & 1, u32::from(s_rt.alive != 0));
            assert_eq!((st_bits >> 1) & 0x3, u32::from(s_rt.alert_state_code));
            assert_eq!(st_bits >> 16, s_rt.alertness_permille);
        }

        // Ray clip against `perimeter_wall_west` (x in [-8.5m, -7.5m], z in [-16m, -8m]):
        // From (0, -10m) aiming West (+pi/2 = +1_570_796 urad), ray must clip at east face x = -7.5m.
        let clipped_west = nomos_m01_ray_clip_range_um(0, -10_000_000, 1_570_796, 15_000_000);
        assert!(
            (7_495_000..=7_505_000).contains(&clipped_west),
            "expected ray to clip at perimeter_wall_west east face (~7.5 m), got {clipped_west} um"
        );

        // Unobstructed eastward ray (-pi/2 = -1_570_796 urad) returns full max_range_um.
        let clear_east = nomos_m01_ray_clip_range_um(0, -10_000_000, -1_570_796, 6_000_000);
        assert_eq!(clear_east, 6_000_000);

        // Watchtower archer (index 1 at (10m, 6.5m, -12m)) aiming West must NOT be self-occluded
        // by watchtower_east beneath its boots, and must clip cleanly in the far western courtyard.
        let archer_x = nomos_m01_sentry_pos_um(1, 0);
        let archer_z = nomos_m01_sentry_pos_um(1, 2);
        let archer_clip = nomos_m01_ray_clip_range_um(archer_x, archer_z, 1_570_796, 18_000_000);
        assert!(
            archer_clip > 15_000_000 && archer_clip < 18_000_000,
            "expected elevated archer westward ray to clear watchtower roof and clip at western crate/wall, got {archer_clip} um"
        );

        // Reset restores genesis state and full 30/30 expedition ammo.
        assert_eq!(nomos_m01_reset(), 3);
        assert_eq!(nomos_m01_tick(), 0);
        assert_eq!(nomos_m01_ammo_current(), 30);
        assert_eq!(nomos_m01_scout_flags() & 1, 0);
        assert_eq!((nomos_m01_scout_flags() >> 5) & 1, 0);
    }

    #[test]
    fn fps_5000km_c_abi_reports_sub_millimeter_precision_vs_naive_f32_jitter() {
        let _lock = TEST_SERIAL.lock().expect("serialize static ABI test");

        assert_eq!(nomos_fps_init(), 1);
        assert_eq!(nomos_fps_step(68_000, 0), 1);

        let rel_err_nm = nomos_fps_camera_rel_error_nm();
        let naive_err_um = nomos_fps_naive_f32_error_um();
        let bolt_depth_um = nomos_fps_bolt_depth_um();

        assert!(
            rel_err_nm < 100_000,
            "expected camera-relative error < 0.1 mm (100,000 nm) at 5,000 km, got {rel_err_nm} nm"
        );
        assert!(
            naive_err_um > 100_000,
            "expected naive absolute f32 error > 100 mm (100,000 um) at 5,000 km, got {naive_err_um} um"
        );
        assert!(
            (55_000..=145_000).contains(&bolt_depth_um),
            "expected 10 cm close-up bolt depth in [55 mm, 145 mm], got {bolt_depth_um} um"
        );

        // Orbiting yaw & pulling full 78 mm bolt travel maintains < 0.1 mm precision.
        assert_eq!(nomos_fps_step(78_000, 820_000), 1);
        assert!(nomos_fps_camera_rel_error_nm() < 100_000);
        assert!(nomos_fps_naive_f32_error_um() > 100_000);
    }

    #[test]
    fn parity_1000_tick_c_abi_produces_expected_blake3_prefix_and_full_digest() {
        let _lock = TEST_SERIAL.lock().expect("serialize static ABI test");

        assert_eq!(nomos_parity_run(0), 1_000);
        let combined = read_parity_blake3(2);
        let combined_hex = bytes_to_hex(&combined);
        assert!(
            combined_hex.starts_with("46a04540"),
            "expected combined_trajectory_blake3 starting with 46a04540, got {combined_hex}"
        );
        assert_eq!(
            combined_hex,
            "46a045403b2a01321a963cdd8059826a5298e790245510e7d40b8f83cdc6c708"
        );
        assert!(nomos_parity_raycast_hits() > 0);
        assert_ne!(nomos_parity_pos_um(0, 1), i64::MIN);
        assert_ne!(nomos_parity_pos_um(1, 1), i64::MIN);
        assert_eq!(nomos_parity_digest_byte(9, 0), 0xFFFF);
        assert_eq!(nomos_parity_digest_byte(2, 32), 0xFFFF);
        assert_eq!(nomos_parity_pos_um(9, 0), i64::MIN);
    }
}
