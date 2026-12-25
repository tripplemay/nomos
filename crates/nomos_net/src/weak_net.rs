//! Pure-Deterministic Weak-Network Simulator (`120ms RTT + 3% Packet Loss`) &
//! 2-Player Co-op Tactical Stealth/Sniper Range Acceptance Scenario.
//!
//! Uses a pure integer `SplitMix64` PRNG (zero OS entropy, zero wall-clock `Instant`/`SystemTime`)
//! so `run_weak_net_coop_range_scenario()` produces 100% bit-identical telemetry across ARM64 Native
//! and `wasm32-unknown-unknown`.

use std::collections::BTreeMap;

use nomos_core::{math::DetMath, CellId, Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_physics::PhysicsStepConfig;
use serde::{Deserialize, Serialize};

use crate::aoi::{
    AoiOccluderAabb, ClientReplicatedView, DeltaReplicationPacket, TransportChannelKind,
};
use crate::prediction::{
    ActorMoveConfig, AuthoritativeActorSnapshot, ClientInputCmd, ClientPredictionSession,
    PredictedActorState, RemoteInterpolationBuffer, RemoteTransformSnapshot, INPUT_FLAG_CROUCH,
    INPUT_FLAG_FIRE,
};
use crate::session::{
    DeterministicPatrolSpec, ServerAuthoritativeSession, WorldPatchPayload,
};
use crate::{
    AntiWallhackAoiPolicy, NetContractError, NetMode, WorldPatchTransaction,
    DEFAULT_PATCH_LOOKAHEAD_TICKS, MAX_HITBOX_REWIND_MS,
};

/// Pure deterministic `SplitMix64` PRNG (zero OS entropy, zero `rand` crate).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicSplitMix64 {
    state: u64,
}

impl DeterministicSplitMix64 {
    /// Initializes a deterministic PRNG stream from `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next deterministic `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a deterministic integer uniformly distributed in `[0, bound)`.
    #[inline]
    pub fn next_bounded(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        self.next_u64() % bound
    }
}

/// Network impairment parameters for [`WeakNetSimulator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeakNetProfile {
    /// Round-trip time in milliseconds (`120 ms` = `60 ms` one-way).
    pub base_rtt_ms: u32,
    /// Symmetric deterministic one-way jitter amplitude in milliseconds (e.g. `±16 ms`).
    pub one_way_jitter_ms: u32,
    /// Packet loss probability in permille (`30` = `3.0%`).
    pub packet_loss_permille: u16,
    /// Fixed simulation tick rate (`60 Hz`).
    pub tick_rate_hz: u32,
    /// Deterministic `SplitMix64` seed.
    pub seed: u64,
}

impl Default for WeakNetProfile {
    fn default() -> Self {
        Self {
            base_rtt_ms: 120,
            one_way_jitter_ms: 16,
            packet_loss_permille: 30, // 3% packet loss
            tick_rate_hz: 60,
            seed: 0x4E4F_4D4F_535F_3131, // "NOMOS_11"
        }
    }
}

/// Pure deterministic packet delay/jitter/loss simulator modeling weak-network links.
#[derive(Clone, Debug)]
pub struct WeakNetSimulator<T> {
    profile: WeakNetProfile,
    rng: DeterministicSplitMix64,
    in_flight: BTreeMap<Tick, Vec<T>>,
    packets_sent: u64,
    packets_dropped: u64,
    packets_delivered: u64,
}

impl<T> WeakNetSimulator<T> {
    /// Creates a new weak-network link simulator from `profile`.
    pub fn new(profile: WeakNetProfile) -> Self {
        Self {
            rng: DeterministicSplitMix64::new(profile.seed),
            profile,
            in_flight: BTreeMap::new(),
            packets_sent: 0,
            packets_dropped: 0,
            packets_delivered: 0,
        }
    }

    /// Total packets submitted to the link.
    #[inline]
    pub const fn packets_sent(&self) -> u64 {
        self.packets_sent
    }

    /// Total packets dropped by simulated loss.
    #[inline]
    pub const fn packets_dropped(&self) -> u64 {
        self.packets_dropped
    }

    /// Total packets delivered at destination.
    #[inline]
    pub const fn packets_delivered(&self) -> u64 {
        self.packets_delivered
    }

    /// Sends an unreliable datagram subject to `packet_loss_permille` and `base_rtt_ms / 2 ± jitter`.
    /// Returns `Some(deliver_tick)` if enqueued, or `None` if dropped by simulated packet loss.
    pub fn send_unreliable(&mut self, current_tick: Tick, payload: T) -> Option<Tick> {
        self.packets_sent = self.packets_sent.saturating_add(1);
        let roll = self.rng.next_bounded(1000) as u16;
        if roll < self.profile.packet_loss_permille {
            self.packets_dropped = self.packets_dropped.saturating_add(1);
            return None;
        }
        let deliver_tick = self.compute_deliver_tick(current_tick);
        self.in_flight.entry(deliver_tick).or_default().push(payload);
        Some(deliver_tick)
    }

    /// Sends a reliable ordered control message (e.g. `T+30` [`WorldPatchTransaction`]): if an
    /// initial transmission drops, automatically adds one deterministic RTT retransmit hop.
    pub fn send_reliable(&mut self, current_tick: Tick, payload: T) -> Tick {
        self.packets_sent = self.packets_sent.saturating_add(1);
        let mut delay_extra_ticks = 0u64;
        let roll = self.rng.next_bounded(1000) as u16;
        if roll < self.profile.packet_loss_permille {
            self.packets_dropped = self.packets_dropped.saturating_add(1);
            self.packets_sent = self.packets_sent.saturating_add(1);
            let rtt_ticks = (u64::from(self.profile.base_rtt_ms)
                * u64::from(self.profile.tick_rate_hz.max(1)))
            .div_ceil(1000);
            delay_extra_ticks = rtt_ticks.max(1);
        }
        let base_deliver = self.compute_deliver_tick(current_tick);
        let deliver_tick = Tick(base_deliver.0.saturating_add(delay_extra_ticks));
        self.in_flight.entry(deliver_tick).or_default().push(payload);
        deliver_tick
    }

    /// Drains all packets arriving on or before `current_tick` in deterministic arrival order.
    pub fn drain_ready(&mut self, current_tick: Tick) -> Vec<T> {
        let ready_ticks: Vec<Tick> = self
            .in_flight
            .range(..=current_tick)
            .map(|(&t, _)| t)
            .collect();
        let mut out = Vec::new();
        for t in ready_ticks {
            if let Some(mut batch) = self.in_flight.remove(&t) {
                self.packets_delivered = self
                    .packets_delivered
                    .saturating_add(batch.len() as u64);
                out.append(&mut batch);
            }
        }
        out
    }

    fn compute_deliver_tick(&mut self, current_tick: Tick) -> Tick {
        let one_way_ms = self.profile.base_rtt_ms / 2;
        let jitter_span = u64::from(self.profile.one_way_jitter_ms).saturating_mul(2) + 1;
        let jitter_offset = self.rng.next_bounded(jitter_span) as i64
            - i64::from(self.profile.one_way_jitter_ms);
        let total_ms = (i64::from(one_way_ms) + jitter_offset).max(16) as u64;
        let hz = u64::from(self.profile.tick_rate_hz.max(1));
        let delay_ticks = (total_ms * hz).div_ceil(1000).max(1);
        Tick(current_tick.0.saturating_add(delay_ticks))
    }
}

/// Complete acceptance report returned by [`run_weak_net_coop_range_scenario`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeakNetRangeReport {
    pub ticks_simulated: u64,
    pub rtt_ms: u32,
    pub packet_loss_permille: u16,
    pub packets_sent: u64,
    pub packets_dropped: u64,
    pub client_rollbacks: u64,
    pub client_replayed_ticks: u64,
    pub remote_interpolation_samples: u32,
    pub lag_comp_hits_confirmed: u32,
    pub lag_comp_rewind_ms: u32,
    pub occluded_enemy_leaks: u32,
    pub enemy_revealed_after_los_open: bool,
    pub late_join_verified: bool,
    pub late_join_snapshot_bytes: usize,
    pub patch_scheduled_tick: Tick,
    pub patch_activated_tick_server: Tick,
    pub patch_activated_tick_clients: Vec<Tick>,
    pub replay_bit_exact: bool,
    pub final_sim_blake3: [u8; 32],
    pub final_physics_blake3: [u8; 32],
    pub report_blake3: [u8; 32],
}

/// Executes the deterministic Phase 3 (M8-M9) 2-Player Co-op Tactical Stealth/Sniper Range
/// acceptance test under `120ms RTT + 3% packet loss`.
///
/// Proves end-to-end:
/// 1. 2 co-op peers (`Udp` + `WebTransport`) predict locally, roll back `JoltPhysicsWorld` on
///    weak-network packet drops, and interpolate each other smoothly via `RemoteInterpolationBuffer`.
/// 2. Sniper hits a laterally strafing enemy under 120ms RTT via `250ms` hitbox lag compensation.
/// 3. Enemy hidden behind a solid stone wall within `CellId::ZERO` has **0** leaks in packet bytes
///    and client RAM until the gate opens.
/// 4. Late-joining Peer 3 restores instantaneously from an AOI-filtered BLAKE3 `MidMatchSnapshot`.
/// 5. A server-scheduled `T+30` `WorldPatchTransaction` (`OpenGate`) activates atomically at the
///    exact identical `Tick(120)` on server + both clients, opening LOS and revealing the occluded
///    enemy immediately, and replays 100% bit-identically under `NetMode::DeterministicReplay`!
pub fn run_weak_net_coop_range_scenario() -> Result<WeakNetRangeReport, NetContractError> {
    let m = MICROMETERS_PER_METER;
    let profile = WeakNetProfile::default();
    let total_ticks: u64 = 160;
    let patch_schedule_tick = Tick(90);
    let patch_expected_activate_tick = Tick(90 + DEFAULT_PATCH_LOOKAHEAD_TICKS); // Tick(120)
    let patch_tx_id = 9_001_u64;

    // 1. Setup authoritative server session in ServerAuthoritative mode.
    let mut server = ServerAuthoritativeSession::new(
        NetMode::ServerAuthoritative,
        PhysicsStepConfig::default(),
        AntiWallhackAoiPolicy::default(),
    )?;

    // Solid stone wall at z = -6m blocking sightline from Peer 1 (x = -2m, z = 0) to Occluded Sentry (x = -2.135m, z = -14m).
    let stone_wall = AoiOccluderAabb::new(
        "stone_gate_wall",
        [-5 * m, 0, -6_500_000],
        [0, 4 * m, -5_500_000],
    )?;
    server.add_static_wall(stone_wall.clone())?;

    // Peer 1 (Sniper over Udp) & Peer 2 (Spotter/Flanker over WebTransport).
    let p1_start = WorldPos::from_micrometers(-2 * m, 0, 0);
    let p2_start = WorldPos::from_micrometers(4 * m, 0, m);
    let p1_entity = server.spawn_player(1, TransportChannelKind::Udp, 1, p1_start, 0, 12)?;
    let p2_entity = server.spawn_player(2, TransportChannelKind::WebTransport, 1, p2_start, 0, 18)?;

    // Enemy A: strictly occluded behind `stone_gate_wall` inside CellId::ZERO with sentinel X coord!
    let occluded_sentinel_x = -2_135_791_i64;
    let occluded_enemy = server.spawn_npc(
        2,
        WorldPos::from_micrometers(occluded_sentinel_x, 0, -14 * m),
        0,
        100,
        None,
    )?;

    // Enemy B: open-courtyard strafing sniper target in the eastern lane (x in [+4m..+14m], z = -15m).
    let strafing_target = server.spawn_npc(
        2,
        WorldPos::from_micrometers(6 * m, 0, -15 * m),
        0,
        100,
        Some(DeterministicPatrolSpec {
            speed_x_um_per_s: 4 * m, // 4 m/s lateral strafe -> moves ~0.67m across 167ms RTT!
            speed_z_um_per_s: 0,
            min_x_um: 5 * m,
            max_x_um: 14 * m,
            min_z_um: -15 * m,
            max_z_um: -15 * m,
            dir_sign: 1,
        }),
    )?;

    // Capture genesis snapshot for deterministic replay verification at the end.
    let genesis_snapshot = server.capture_mid_match_snapshot()?;

    // 2. Initialize Peer 1 & Peer 2 local prediction sessions, replicated views, and interpolation buffers.
    let mut p1_pred = ClientPredictionSession::new(
        1,
        p1_entity,
        PhysicsStepConfig::default(),
        ActorMoveConfig::default(),
        PredictedActorState {
            position: p1_start,
            velocity_um_per_s: [0; 3],
            yaw_micro_rad: 0,
            pitch_micro_rad: 0,
            crouching: false,
            grounded: true,
        },
    )?;
    p1_pred.add_static_wall(&stone_wall)?;

    let mut p2_pred = ClientPredictionSession::new(
        2,
        p2_entity,
        PhysicsStepConfig::default(),
        ActorMoveConfig::default(),
        PredictedActorState {
            position: p2_start,
            velocity_um_per_s: [0; 3],
            yaw_micro_rad: 0,
            pitch_micro_rad: 0,
            crouching: false,
            grounded: true,
        },
    )?;
    p2_pred.add_static_wall(&stone_wall)?;

    let mut p1_view = ClientReplicatedView::new();
    let mut p2_view = ClientReplicatedView::new();
    let mut p1_remote_p2_interp = RemoteInterpolationBuffer::new(32);
    let mut p1_remote_target_interp = RemoteInterpolationBuffer::new(32);

    let mut p1_staged_patches: BTreeMap<Tick, Vec<WorldPatchTransaction>> = BTreeMap::new();
    let mut p2_staged_patches: BTreeMap<Tick, Vec<WorldPatchTransaction>> = BTreeMap::new();
    let mut p1_activated_patch_tick: Option<Tick> = None;
    let mut p2_activated_patch_tick: Option<Tick> = None;

    // 3. Bidirectional weak-network channels (120ms RTT + 3% packet loss).
    let mut uplink: WeakNetSimulator<(u32, ClientInputCmd)> = WeakNetSimulator::new(profile);
    let mut downlink: WeakNetSimulator<(u32, DeltaReplicationPacket)> = WeakNetSimulator::new(
        WeakNetProfile {
            seed: profile.seed ^ 0xA5A5_5A5A_1234_5678,
            ..profile
        },
    );
    let mut reliable_patches: WeakNetSimulator<(u32, WorldPatchTransaction)> =
        WeakNetSimulator::new(WeakNetProfile {
            seed: profile.seed ^ 0x55AA_33CC_9911_7722,
            ..profile
        });

    let mut occluded_enemy_leaks: u32 = 0;
    let mut enemy_revealed_after_los_open = false;
    let mut late_join_verified = false;
    let mut late_join_snapshot_bytes: usize = 0;
    let mut remote_interpolation_samples: u32 = 0;
    let mut sniper_fired = false;
    let mut pkt_seq: u32 = 0;

    let sentinel_str = occluded_sentinel_x.to_string();

    // 4. Main fixed-step 60Hz simulation loop.
    for tick_num in 1..=total_ticks {
        let now = Tick(tick_num);

        // --- Client-side atomic activation of any staged T+30 patches at exact activate_at_tick ---
        if let Some(due_p1) = p1_staged_patches.remove(&now) {
            for tx in due_p1 {
                if tx.transaction_id == patch_tx_id {
                    p1_activated_patch_tick = Some(now);
                }
            }
        }
        if let Some(due_p2) = p2_staged_patches.remove(&now) {
            for tx in due_p2 {
                if tx.transaction_id == patch_tx_id {
                    p2_activated_patch_tick = Some(now);
                }
            }
        }

        // --- Peer 1 & Peer 2 generate quantized ClientInputCmds and predict locally ---
        let mut p1_cmd = ClientInputCmd {
            sequence: tick_num as u32,
            tick: now,
            // Stay aligned behind stone_gate_wall (x around -2m) while creeping slightly forward/back
            // so Peer 1 stays occluded from `occluded_enemy` until Tick(120), yet has clear sight to `strafing_target`!
            move_x_q: 0,
            move_z_q: if tick_num <= 25 {
                -600
            } else if tick_num <= 45 {
                400
            } else {
                0
            },
            aim_yaw_micro_rad: 0,
            aim_pitch_micro_rad: 0,
            action_flags: if tick_num <= 45 { INPUT_FLAG_CROUCH } else { 0 },
            perceived_target_tick: Tick(tick_num.saturating_sub(5)),
        };

        // At Tick(62), Peer 1 has interpolated `strafing_target` in view at perceived tick ~56 (100ms prior
        // accounting for downlink delay + interpolation buffer) and fires a lag-compensated sniper shot!
        if tick_num == 62 && !sniper_fired {
            let perceived_tick = p1_view.last_applied_tick().max(Tick(54));
            if let Some(perceived_target) = p1_view.get(strafing_target) {
                let shooter_pos = p1_pred.current_state().position;
                let eye_y = shooter_pos.0.y.saturating_add(1_550_000);
                let target_head_y = perceived_target.position.0.y.saturating_add(1_350_000);
                let dx = (i128::from(perceived_target.position.0.x) - i128::from(shooter_pos.0.x))
                    as f64;
                let dy = (i128::from(target_head_y) - i128::from(eye_y)) as f64;
                let dz = (i128::from(perceived_target.position.0.z) - i128::from(shooter_pos.0.z))
                    as f64;
                let horiz = DetMath::sqrt_f64(dx * dx + dz * dz).max(1.0);
                // Match aim_direction_f64: x = -sin(yaw)*cos(pitch), z = -cos(yaw)*cos(pitch), y = sin(pitch)
                let yaw_rad = DetMath::atan2_f64(-dx, -dz);
                let pitch_rad = DetMath::atan2_f64(dy, horiz);

                p1_cmd.aim_yaw_micro_rad = DetMath::round_f64(yaw_rad * 1_000_000.0) as i32;
                p1_cmd.aim_pitch_micro_rad = DetMath::round_f64(pitch_rad * 1_000_000.0) as i32;
                p1_cmd.action_flags |= INPUT_FLAG_FIRE;
                p1_cmd.perceived_target_tick = perceived_tick;
                sniper_fired = true;
            }
        }

        let p2_cmd = ClientInputCmd {
            sequence: tick_num as u32,
            tick: now,
            move_x_q: if tick_num <= 50 { 700 } else { -500 },
            move_z_q: if tick_num <= 70 { -750 } else { 0 },
            aim_yaw_micro_rad: 0,
            aim_pitch_micro_rad: 0,
            action_flags: 0,
            perceived_target_tick: Tick(tick_num.saturating_sub(5)),
        };

        let _ = p1_pred.predict_tick(p1_cmd)?;
        let _ = p2_pred.predict_tick(p2_cmd)?;

        // Transmit inputs over 120ms RTT + 3% loss uplink (sniper shot uses reliable-priority retransmit if dropped).
        if p1_cmd.is_firing() {
            let _ = uplink.send_reliable(now, (1, p1_cmd));
        } else {
            let _ = uplink.send_unreliable(now, (1, p1_cmd));
        }
        let _ = uplink.send_unreliable(now, (2, p2_cmd));

        // --- Deliver arrived uplink commands to authoritative server ---
        for (peer_id, cmd) in uplink.drain_ready(now) {
            server.submit_peer_input(peer_id, cmd);
        }

        // --- Authoritative server fixed tick ---
        let _summary = server.step_tick()?;

        // --- Phase C: Tick 85 mid-match late joiner (Peer 3) ---
        if now == Tick(85) {
            let late_snap = server.capture_mid_match_snapshot_for_joiner(
                3,
                1,
                WorldPos::from_micrometers(-2 * m, 0, 0),
            )?;
            let wire = late_snap.to_ron_bytes()?;
            late_join_snapshot_bytes = wire.len();
            // Even mid-match join snapshot MUST NOT leak the occluded enemy behind stone_gate_wall!
            let wire_str = core::str::from_utf8(&wire)
                .map_err(|e| NetContractError::Serialization(e.to_string()))?;
            if wire_str.contains(&sentinel_str) {
                occluded_enemy_leaks = occluded_enemy_leaks.saturating_add(1);
            }
            let verified = crate::session::MidMatchSnapshot::from_ron_bytes_verified(&wire)?;
            let late_view = verified.hydrate_client_view()?;
            late_join_verified =
                late_view.last_applied_tick() == Tick(85) && !late_view.contains_entity(occluded_enemy);
        }

        // --- Phase D: Tick 90 server schedules T+30 OpenGate patch activating at Tick(120) ---
        if now == patch_schedule_tick {
            let tx = server.schedule_t_plus_30_patch(
                patch_tx_id,
                CellId::ZERO,
                "slot_stone_gate_breach",
                &WorldPatchPayload::OpenGate {
                    occluder_label: "stone_gate_wall".to_owned(),
                },
            )?;
            // Pre-distribute over reliable channel well ahead of Tick(120).
            let _ = reliable_patches.send_reliable(now, (1, tx.clone()));
            let _ = reliable_patches.send_reliable(now, (2, tx));
        }

        // --- Server builds AOI-filtered Iris delta packets and dispatches over 120ms/3% downlink ---
        for peer_id in [1_u32, 2_u32] {
            pkt_seq = pkt_seq.saturating_add(1);
            let pkt = server.build_delta_packet_for_peer(peer_id, pkt_seq)?;

            // Security check on Peer 1 outbound packet before gate opens at Tick(120):
            if peer_id == 1 && now < patch_expected_activate_tick {
                let bytes = pkt.to_ron_bytes()?;
                let text = core::str::from_utf8(&bytes)
                    .map_err(|e| NetContractError::Serialization(e.to_string()))?;
                if text.contains(&sentinel_str)
                    || pkt.entity_deltas.iter().any(|d| d.entity_id == occluded_enemy)
                {
                    occluded_enemy_leaks = occluded_enemy_leaks.saturating_add(1);
                }
            }
            let _ = downlink.send_unreliable(now, (peer_id, pkt));
        }

        // --- Clients receive reliable T+30 patches and stage them ---
        for (peer_id, tx) in reliable_patches.drain_ready(now) {
            tx.verify_ready_for_staging(now, 1)?;
            server.acknowledge_patch_delivery(peer_id, tx.transaction_id);
            if peer_id == 1 {
                p1_staged_patches
                    .entry(tx.activate_at_tick)
                    .or_default()
                    .push(tx);
            } else if peer_id == 2 {
                p2_staged_patches
                    .entry(tx.activate_at_tick)
                    .or_default()
                    .push(tx);
            }
        }

        // --- Clients receive downlink delta packets, reconcile Jolt rollback, and interpolate peers ---
        for (peer_id, pkt) in downlink.drain_ready(now) {
            let auth_snap = AuthoritativeActorSnapshot {
                tick: pkt.tick,
                last_acked_input_seq: pkt.ack_input_seq,
                state: PredictedActorState {
                    position: pkt.observer_state.position,
                    velocity_um_per_s: pkt.observer_state.velocity_um_per_s,
                    yaw_micro_rad: pkt.observer_state.yaw_micro_rad,
                    pitch_micro_rad: pkt.observer_state.pitch_micro_rad,
                    crouching: pkt.observer_state.crouching,
                    grounded: pkt.observer_state.grounded,
                },
            };

            if peer_id == 1 {
                let _ = p1_pred.reconcile_server_snapshot(&auth_snap)?;
                p1_view.apply_delta_packet(&pkt);

                if now < patch_expected_activate_tick && p1_view.contains_entity(occluded_enemy) {
                    occluded_enemy_leaks = occluded_enemy_leaks.saturating_add(1);
                }
                if now > patch_expected_activate_tick && p1_view.contains_entity(occluded_enemy) {
                    enemy_revealed_after_los_open = true;
                }

                // Feed Peer 2 & strafing target snapshots into deterministic interpolation buffers.
                if let Some(p2_state) = p1_view.get(p2_entity) {
                    p1_remote_p2_interp.push_snapshot(RemoteTransformSnapshot {
                        tick: pkt.tick,
                        position: p2_state.position,
                        yaw_micro_rad: p2_state.yaw_micro_rad,
                        pitch_micro_rad: p2_state.pitch_micro_rad,
                        crouching: p2_state.crouching,
                    });
                    if p1_remote_p2_interp
                        .sample_interpolated(Tick(pkt.tick.0.saturating_sub(1)), 500)
                        .is_some()
                    {
                        remote_interpolation_samples =
                            remote_interpolation_samples.saturating_add(1);
                    }
                }
                if let Some(tgt) = p1_view.get(strafing_target) {
                    p1_remote_target_interp.push_snapshot(RemoteTransformSnapshot {
                        tick: pkt.tick,
                        position: tgt.position,
                        yaw_micro_rad: tgt.yaw_micro_rad,
                        pitch_micro_rad: tgt.pitch_micro_rad,
                        crouching: tgt.crouching,
                    });
                }
            } else if peer_id == 2 {
                let _ = p2_pred.reconcile_server_snapshot(&auth_snap)?;
                p2_view.apply_delta_packet(&pkt);
            }
        }
    }

    // 5. Replay entire match from genesis under NetMode::DeterministicReplay and verify 100% parity!
    let replay_stream = server.export_replay_stream(genesis_snapshot);
    let replay_report = replay_stream.replay_and_verify()?;

    let lag_comp_hits = server.combat_hits();
    let lag_comp_rewind_ms = lag_comp_hits
        .first()
        .map(|h| h.rewind_ms)
        .unwrap_or(0);
    let patch_activated_tick_server = server
        .activated_patches()
        .iter()
        .find(|&&(_, id)| id == patch_tx_id)
        .map(|&(t, _)| t)
        .unwrap_or(Tick::GENESIS);

    let patch_activated_tick_clients = vec![
        p1_activated_patch_tick.unwrap_or(Tick::GENESIS),
        p2_activated_patch_tick.unwrap_or(Tick::GENESIS),
    ];

    let packets_sent =
        uplink.packets_sent() + downlink.packets_sent() + reliable_patches.packets_sent();
    let packets_dropped =
        uplink.packets_dropped() + downlink.packets_dropped() + reliable_patches.packets_dropped();

    let mut report = WeakNetRangeReport {
        ticks_simulated: total_ticks,
        rtt_ms: profile.base_rtt_ms,
        packet_loss_permille: profile.packet_loss_permille,
        packets_sent,
        packets_dropped,
        client_rollbacks: p1_pred.total_rollbacks() + p2_pred.total_rollbacks(),
        client_replayed_ticks: p1_pred.total_replayed_ticks() + p2_pred.total_replayed_ticks(),
        remote_interpolation_samples,
        lag_comp_hits_confirmed: lag_comp_hits.len() as u32,
        lag_comp_rewind_ms,
        occluded_enemy_leaks,
        enemy_revealed_after_los_open,
        late_join_verified,
        late_join_snapshot_bytes,
        patch_scheduled_tick: patch_schedule_tick,
        patch_activated_tick_server,
        patch_activated_tick_clients,
        replay_bit_exact: replay_report.bit_exact_match,
        final_sim_blake3: server.sim_world_blake3(),
        final_physics_blake3: server.physics_blake3(),
        report_blake3: [0u8; 32],
    };

    // Sanity check rewind window constraint.
    if report.lag_comp_rewind_ms > MAX_HITBOX_REWIND_MS {
        return Err(NetContractError::RewindWindowExceeded {
            requested_ms: report.lag_comp_rewind_ms,
            max_ms: MAX_HITBOX_REWIND_MS,
        });
    }

    let report_ron =
        ron::to_string(&report).map_err(|e| NetContractError::Serialization(e.to_string()))?;
    report.report_blake3 = *blake3::hash(report_ron.as_bytes()).as_bytes();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weak_net_120ms_3pct_loss_2player_coop_acceptance_and_determinism_proof() {
        let r1 = run_weak_net_coop_range_scenario().expect("weak-net co-op scenario must succeed");
        let r2 = run_weak_net_coop_range_scenario().expect("repeat scenario must succeed");

        // 100% deterministic across repeated invocations (SplitMix64 + zero wall clocks)!
        assert_eq!(r1, r2);
        assert_eq!(r1.rtt_ms, 120);
        assert_eq!(r1.packet_loss_permille, 30);
        assert!(r1.packets_sent > 200);
        assert!(
            r1.packets_dropped > 0,
            "3% loss link must drop at least 1 packet to exercise rollback"
        );

        // Prediction & Jolt rollback reconciliation exercised under 120ms RTT + 3% loss!
        assert!(
            r1.client_rollbacks > 0 && r1.client_replayed_ticks > 0,
            "expected real rollbacks under 120ms RTT + 3% packet loss, got {r1:?}"
        );
        assert!(r1.remote_interpolation_samples > 20);

        // 250ms hitbox lag compensation confirmed sniper hit under 120ms RTT!
        assert_eq!(
            r1.lag_comp_hits_confirmed, 1,
            "expected lag-compensated sniper hit on moving target under 120ms RTT"
        );
        assert!(r1.lag_comp_rewind_ms > 0 && r1.lag_comp_rewind_ms <= MAX_HITBOX_REWIND_MS);

        // Hardware-grade Anti-DMA-Wallhack: ZERO occluded enemy leaks prior to gate open, immediate reveal after!
        assert_eq!(r1.occluded_enemy_leaks, 0);
        assert!(r1.enemy_revealed_after_los_open);

        // Mid-match late join verified with AOI filtering and BLAKE3 integrity!
        assert!(r1.late_join_verified);
        assert!(r1.late_join_snapshot_bytes > 0);

        // Two-phase T+30 WorldPatchTransaction activated atomically at identical Tick(120) across server + both clients!
        assert_eq!(r1.patch_scheduled_tick, Tick(90));
        assert_eq!(r1.patch_activated_tick_server, Tick(120));
        assert_eq!(r1.patch_activated_tick_clients, vec![Tick(120), Tick(120)]);

        // NetMode::DeterministicReplay matched SimWorld + JoltPhysicsWorld + T+30 activation bit-for-bit!
        assert!(r1.replay_bit_exact);
    }
}
