//! Isolated `wasm32-unknown-unknown` guest executing the 1,000-tick `nomos_physics` parity
//! scenario with zero host imports.
//!
//! Only the four C-ABI export attributes carry `#[allow(unsafe_code)]`; there are zero `unsafe`
//! blocks and zero raw pointer dereferences anywhere in this crate.

use std::sync::Mutex;

use nomos_physics::parity::{run_1000_tick_parity_scenario, ParityReport};

static LAST_REPORT: Mutex<Option<ParityReport>> = Mutex::new(None);

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_parity_run(seed_offset_m: i32) -> u32 {
    let Ok(report) = run_1000_tick_parity_scenario(seed_offset_m) else {
        return 0;
    };
    let ticks = report.ticks_simulated as u32;
    if let Ok(mut guard) = LAST_REPORT.lock() {
        *guard = Some(report);
    }
    ticks
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_parity_digest_byte(which: u32, index: u32) -> u32 {
    let Ok(guard) = LAST_REPORT.lock() else {
        return 0xFFFF;
    };
    let Some(report) = guard.as_ref() else {
        return 0xFFFF;
    };
    let idx = index as usize;
    if idx >= 32 {
        return 0xFFFF;
    }
    let byte = match which {
        0 => report.sim_world_blake3[idx],
        1 => report.physics_world_blake3[idx],
        2 => report.combined_trajectory_blake3[idx],
        _ => return 0xFFFF,
    };
    u32::from(byte)
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_parity_pos_um(which: u32, axis: u32) -> i64 {
    let Ok(guard) = LAST_REPORT.lock() else {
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
    match axis {
        0 => pos.0.x,
        1 => pos.0.y,
        2 => pos.0.z,
        _ => i64::MIN,
    }
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn nomos_parity_raycast_hits() -> u32 {
    let Ok(guard) = LAST_REPORT.lock() else {
        return 0;
    };
    guard.as_ref().map_or(0, |r| r.raycast_hits_total)
}
