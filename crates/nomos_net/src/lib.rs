#![forbid(unsafe_code)]
//! `nomos_net` — Dual-Mode Authoritative Network, Replay Kernel & Runtime AI Director.
//!
//! Architectural Laws Enforced:
//! 1. **Dual-Mode Homology**: [`NetMode::ServerAuthoritative`] (fixed-step prediction/rollback,
//!    250ms hitbox lag compensation, anti-DMA-wallhack AOI, Iris-style delta replication,
//!    instant mid-match join) and [`NetMode::DeterministicReplay`] (single-player / tactical
//!    deterministic input-stream replay) share the exact same `SimWorld` & `JoltPhysicsWorld`.
//! 2. **Two-Phase Frame-Aligned Runtime AI Sync**: Authoritative AI director patches distribute as
//!    [`WorldPatchTransaction`] scheduled at `activate_at_tick = T + 30` (default lookahead) and
//!    record verbatim into the deterministic replay stream.
//! 3. **DeepMind `CaMeL` 4 Gates & 5-Tier VRAM Arbiter**: Server-authoritative Runtime AI Director
//!    enforces compile-time zero raw-text contact, dynamic `CapabilityMask -> ConstrainedGrammarMask`
//!    token masking, `<15MB` sanitized 3-layer causal memory, `<15ms` `nomos_nav` CoW poison check
//!    with `0ms` offline fallback, room token-bucket anti-DoS, and 5-tier `1 Token/Frame <= 1.5ms`
//!    VRAM arbitration.

pub mod aoi;
pub mod director;
pub mod prediction;
pub mod session;
pub mod udp_transport;
pub mod weak_net;

use nomos_core::{CellId, Tick};
use nomos_ecs::EntityId;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use aoi::{
    AntiWallhackAoiFilter, AoiOccluderAabb, ClientReplicatedView, DeltaReplicationPacket,
    DirtyComponentBitmap, ObserverReplicationState, ReplicatedEntityDelta, ReplicatedEntityState,
    TransportChannelKind, COMP_ALERT_STATE, COMP_AMMO, COMP_HEALTH, COMP_STANCE, COMP_TRANSFORM,
    COMP_VELOCITY,
};
pub use director::{
    run_camel_director_security_audit, ActSummaryCard, CamelSecurityAuditReport, CausalEventEntry,
    CausalFactTriple, CausalMemoryLedger, CausalTripleKey, ConstrainedGrammarMask,
    ConstrainedNpcAction, CurtainCheckMode, DirectorPatchOutcome, DirectorPatchRequest,
    DirectorSecurityError, GenerativeSlotKind, GrammarTokenSymbol, GrammarViolationError,
    HardwareVramTier, L2ConservationRules, LlmModelTier, NpcCapabilityMask, PrefillSchedule,
    PrivilegedDirectorTelemetry, RegisteredGenerativeSlot, RoomTokenBucket,
    RoomTokenBucketConfig, RuntimeAiDirector, TokenFrameThrottler, TokenStepDecision,
    VramAllocationPolicy, VramBudgetArbiter, MAX_CAUSAL_MEMORY_BYTES,
    MAX_FRAME_DECODE_BUDGET_US, MAX_TOKENS_PER_FRAME,
};
pub use prediction::{
    ray_vs_vertical_capsule_um, step_actor_kinematics, ActorMoveConfig, AuthoritativeActorSnapshot,
    ClientInputCmd, ClientPredictionSession, HitboxCapsule, HitboxFrameSnapshot, HitboxHistoryRing,
    InterpolatedRemotePose, LagCompHitResult, PredictedActorState, ReconciliationReport,
    RemoteInterpolationBuffer, RemoteTransformSnapshot, INPUT_FLAG_CROUCH, INPUT_FLAG_FIRE,
    INPUT_FLAG_INTERACT, INPUT_FLAG_JUMP, INPUT_FLAG_SPRINT,
};
pub use session::{
    DeterministicReplayStream, MidMatchSnapshot, ReplayVerificationReport,
    ServerAuthoritativeSession, ServerTickSummary, SessionActorRecord, WorldPatchPayload,
};
pub use weak_net::{
    run_weak_net_coop_range_scenario, DeterministicSplitMix64, WeakNetProfile, WeakNetRangeReport,
    WeakNetSimulator,
};
pub use udp_transport::{
    chunk_snapshot_bytes, decode_wire_message, encode_wire_message, LoopbackUdpRangeReport,
    SnapshotReassembler, WireMessage, MAX_SNAPSHOT_CHUNK_BYTES, MAX_UDP_PACKET_BYTES, WIRE_MAGIC,
    WIRE_PROTOCOL_VERSION,
};
#[cfg(not(target_arch = "wasm32"))]
pub use udp_transport::run_live_udp_coop_range_verification;

/// Default lookahead buffer (`30` ticks = `500 ms` @ 60Hz) for atomic [`WorldPatchTransaction`] activation.
pub const DEFAULT_PATCH_LOOKAHEAD_TICKS: u64 = 30;

/// Maximum server-side hitbox rewind window in milliseconds (`250 ms`).
pub const MAX_HITBOX_REWIND_MS: u32 = 250;

/// Dual network / replay operating mode over the deterministic [`nomos_ecs::SimWorld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NetMode {
    /// Mainstream 3D multiplayer default: server authoritative + local prediction/rollback + anti-wallhack AOI.
    ServerAuthoritative,
    /// Single-player / tactical sandbox / automated CI verification: deterministic input-stream replay.
    DeterministicReplay,
}

/// Two-phase frame-aligned dynamic world / runtime AI patch transaction.
///
/// Generated exclusively on the authoritative host/server and pre-distributed ahead of
/// `activate_at_tick` (typically `proposed_at_tick + 30`) so all peers and replay logs
/// apply the exact mutation at the identical [`Tick`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldPatchTransaction {
    pub transaction_id: u64,
    pub proposed_at_tick: Tick,
    pub activate_at_tick: Tick,
    pub target_cell: CellId,
    pub generative_slot_id: String,
    pub patch_ron_payload: String,
    pub payload_blake3: [u8; 32],
}

/// Errors returned while scheduling, verifying, or executing networking contracts.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum NetContractError {
    #[error("tick overflow while computing activate_at_tick from {0:?} + {1}")]
    ActivationTickOverflow(Tick, u64),
    #[error("insufficient patch lookahead: current={current:?}, activate_at={activate_at:?}, min_lookahead={min_lookahead}")]
    InsufficientLookahead {
        current: Tick,
        activate_at: Tick,
        min_lookahead: u64,
    },
    #[error("WorldPatchTransaction BLAKE3 payload digest mismatch for tx #{0}")]
    PayloadDigestMismatch(u64),
    #[error("hitbox rewind window exceeded: requested {requested_ms}ms > max {max_ms}ms")]
    RewindWindowExceeded { requested_ms: u32, max_ms: u32 },
    #[error("invalid tick_rate_hz: must be non-zero")]
    InvalidTickRate,
    #[error("unknown peer id: {0}")]
    UnknownPeer(u32),
    #[error("unknown entity id: {0:?}")]
    UnknownEntity(EntityId),
    #[error("missing rollback checkpoint for tick {0:?}")]
    MissingRollbackCheckpoint(Tick),
    #[error("MidMatchSnapshot BLAKE3 digest verification failed at tick {0:?}")]
    SnapshotDigestMismatch(Tick),
    #[error("deterministic replay state mismatch: {0}")]
    ReplayMismatch(String),
    #[error("serialization error: {0}")]
    Serialization(String),
    #[error("physics backend error: {0}")]
    Physics(String),
    #[error("ECS kernel error: {0}")]
    Ecs(String),
}

impl WorldPatchTransaction {
    /// Constructs a [`WorldPatchTransaction`] scheduled at `proposed_at_tick + lookahead_ticks`
    /// (use [`DEFAULT_PATCH_LOOKAHEAD_TICKS`] for standard `T + 30` two-phase commits).
    pub fn schedule_new(
        transaction_id: u64,
        proposed_at_tick: Tick,
        lookahead_ticks: u64,
        target_cell: CellId,
        generative_slot_id: impl Into<String>,
        patch_ron_payload: impl Into<String>,
    ) -> Result<Self, NetContractError> {
        let activate_at_tick = proposed_at_tick.advance(lookahead_ticks).ok_or(
            NetContractError::ActivationTickOverflow(proposed_at_tick, lookahead_ticks),
        )?;
        let payload = patch_ron_payload.into();
        let payload_blake3 = *blake3::hash(payload.as_bytes()).as_bytes();
        Ok(Self {
            transaction_id,
            proposed_at_tick,
            activate_at_tick,
            target_cell,
            generative_slot_id: generative_slot_id.into(),
            patch_ron_payload: payload,
            payload_blake3,
        })
    }

    /// Verifies both BLAKE3 integrity and minimum lookahead margin relative to `current_tick`.
    pub fn verify_ready_for_staging(
        &self,
        current_tick: Tick,
        min_lookahead_ticks: u64,
    ) -> Result<(), NetContractError> {
        let actual_digest = *blake3::hash(self.patch_ron_payload.as_bytes()).as_bytes();
        if actual_digest != self.payload_blake3 {
            return Err(NetContractError::PayloadDigestMismatch(self.transaction_id));
        }
        let margin = self.activate_at_tick.ticks_since(current_tick).unwrap_or(0);
        if self.activate_at_tick < current_tick || margin < min_lookahead_ticks {
            return Err(NetContractError::InsufficientLookahead {
                current: current_tick,
                activate_at: self.activate_at_tick,
                min_lookahead: min_lookahead_ticks,
            });
        }
        Ok(())
    }
}

/// Anti-DMA-wallhack Area-of-Interest (AOI) filter rule.
///
/// If an enemy entity is outside the `CellId` Chebyshev radius OR occluded behind solid walls,
/// the authoritative server withholds its coordinates completely from client replication packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AntiWallhackAoiPolicy {
    pub max_cell_radius: u32,
    pub enforce_los_occlusion: bool,
}

impl Default for AntiWallhackAoiPolicy {
    fn default() -> Self {
        Self {
            max_cell_radius: 2,
            enforce_los_occlusion: true,
        }
    }
}

impl AntiWallhackAoiPolicy {
    /// Determines whether `subject` in `subject_cell` may be replicated to an observer in `observer_cell`.
    #[inline]
    pub fn should_replicate_entity(
        self,
        _subject: EntityId,
        observer_cell: CellId,
        subject_cell: CellId,
        has_line_of_sight_envelope: bool,
    ) -> bool {
        if observer_cell.chebyshev_distance(subject_cell) > self.max_cell_radius {
            return false;
        }
        if self.enforce_los_occlusion && !has_line_of_sight_envelope {
            return false;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_patch_transaction_enforces_t_plus_30_lookahead_and_blake3() {
        let tx = WorldPatchTransaction::schedule_new(
            1,
            Tick(100),
            DEFAULT_PATCH_LOOKAHEAD_TICKS,
            CellId::new(2, 0, -1),
            "slot_north_gate_ambush",
            "(spawn_barricade: true)",
        )
        .expect("schedule T+30 patch");

        assert_eq!(tx.activate_at_tick, Tick(130));
        assert!(tx.verify_ready_for_staging(Tick(100), 30).is_ok());
        assert_eq!(
            tx.verify_ready_for_staging(Tick(115), 20),
            Err(NetContractError::InsufficientLookahead {
                current: Tick(115),
                activate_at: Tick(130),
                min_lookahead: 20,
            })
        );
    }

    #[test]
    fn anti_wallhack_aoi_blocks_occluded_or_distant_entities() {
        let policy = AntiWallhackAoiPolicy::default();
        let e = EntityId::new(5, 1);
        assert!(policy.should_replicate_entity(e, CellId::ZERO, CellId::new(1, 0, 1), true));
        // Occluded behind wall -> zero coordinates sent to client memory!
        assert!(!policy.should_replicate_entity(e, CellId::ZERO, CellId::new(1, 0, 1), false));
        // Beyond cell radius -> filtered out
        assert!(!policy.should_replicate_entity(e, CellId::ZERO, CellId::new(5, 0, 0), true));
    }
}
