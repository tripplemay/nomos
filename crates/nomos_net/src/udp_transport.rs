//! Cross-Platform Deterministic UDP Wire Framing (`NMN2`) & Live OS Loopback
//! Multi-Client Server-Authoritative Networking Verification (`nomos net-probe`).
//!
//! - The wire framing codec ([`WireMessage`], [`encode_wire_message`], [`decode_wire_message`],
//!   [`SnapshotReassembler`]) is 100% pure, deterministic, `#![forbid(unsafe_code)]`, and
//!   compiles cleanly on Native and `wasm32-unknown-unknown`.
//! - The real OS `std::net::UdpSocket` loopback runner ([`run_live_udp_coop_range_verification`])
//!   is gated behind `#[cfg(not(target_arch = "wasm32"))]` so `nomos_net` remains WASM-clean.

use std::collections::BTreeMap;

use nomos_core::{Tick, WorldPos};
use nomos_ecs::EntityId;
use serde::{Deserialize, Serialize};

use crate::aoi::{
    DeltaReplicationPacket, ReplicatedEntityDelta, ReplicatedEntityState, TransportChannelKind,
    COMP_ALERT_STATE, COMP_AMMO, COMP_HEALTH, COMP_STANCE, COMP_TRANSFORM, COMP_VELOCITY,
};
use crate::prediction::ClientInputCmd;
use crate::session::MidMatchSnapshot;
use crate::{NetContractError, WorldPatchTransaction};

/// 4-byte framing magic for Nomos v2 UDP datagrams.
pub const WIRE_MAGIC: [u8; 4] = *b"NMN2";

/// Protocol version encoded in the `NMN2` header.
pub const WIRE_PROTOCOL_VERSION: u16 = 2;

/// Fixed binary header size:
/// `[magic:4][version:2][kind:1][flags:1][payload_len:4][blake3_tag:4]`.
pub const WIRE_HEADER_BYTES: usize = 16;

/// MTU-safe maximum UDP datagram size (`1400 B` leaves room for IPv4/IPv6 + UDP headers).
pub const MAX_UDP_PACKET_BYTES: usize = 1400;

/// Maximum raw snapshot payload bytes carried inside a single [`WireMessage::JoinSnapshotChunk`].
/// Binary-packed chunks use 44 bytes of chunk metadata + 16 bytes header = `<= 960 B` total.
pub const MAX_SNAPSHOT_CHUNK_BYTES: usize = 900;

const KIND_JOIN_REQUEST: u8 = 1;
const KIND_JOIN_SNAPSHOT_CHUNK: u8 = 2;
const KIND_JOIN_ACK: u8 = 3;
const KIND_CLIENT_INPUT: u8 = 4;
const KIND_SERVER_DELTA: u8 = 5;
const KIND_STAGED_PATCH: u8 = 6;
const KIND_PATCH_ACK: u8 = 7;
const KIND_HIT_VERDICT: u8 = 8;

/// Strongly typed wire message carried inside MTU-safe `NMN2` datagrams.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireMessage {
    JoinRequest {
        client_id: u32,
        team_id: u16,
        channel: TransportChannelKind,
    },
    JoinSnapshotChunk {
        snapshot_id: u64,
        chunk_index: u16,
        total_chunks: u16,
        snapshot_blake3: [u8; 32],
        bytes: Vec<u8>,
    },
    JoinAck {
        client_id: u32,
        snapshot_id: u64,
        snapshot_tick: Tick,
    },
    ClientInput {
        client_id: u32,
        cmd: ClientInputCmd,
    },
    ServerDelta {
        packet: DeltaReplicationPacket,
    },
    StagedPatch {
        tx: WorldPatchTransaction,
    },
    PatchAck {
        client_id: u32,
        tx_id: u64,
    },
    HitVerdict {
        client_id: u32,
        tick: Tick,
        target_entity_bits: u64,
        damage: u16,
        rewind_ms: u32,
    },
}

fn encode_entity_state_bin(buf: &mut Vec<u8>, s: &ReplicatedEntityState) {
    buf.extend_from_slice(&s.entity_id.index.to_le_bytes());
    buf.extend_from_slice(&s.entity_id.generation.to_le_bytes());
    buf.extend_from_slice(&s.team_id.to_le_bytes());
    buf.extend_from_slice(&s.position.0.x.to_le_bytes());
    buf.extend_from_slice(&s.position.0.y.to_le_bytes());
    buf.extend_from_slice(&s.position.0.z.to_le_bytes());
    buf.extend_from_slice(&s.yaw_micro_rad.to_le_bytes());
    buf.extend_from_slice(&s.pitch_micro_rad.to_le_bytes());
    buf.extend_from_slice(&s.velocity_um_per_s[0].to_le_bytes());
    buf.extend_from_slice(&s.velocity_um_per_s[1].to_le_bytes());
    buf.extend_from_slice(&s.velocity_um_per_s[2].to_le_bytes());
    buf.extend_from_slice(&s.health.to_le_bytes());
    buf.extend_from_slice(&s.ammo.to_le_bytes());
    let flags = u8::from(s.crouching) | (u8::from(s.grounded) << 1);
    buf.push(flags);
    buf.extend_from_slice(&s.alert_level_permille.to_le_bytes());
}

fn read_bytes<const N: usize>(data: &[u8], pos: &mut usize) -> Result<[u8; N], NetContractError> {
    let end = pos
        .checked_add(N)
        .ok_or_else(|| NetContractError::Serialization("binary decode overflow".to_owned()))?;
    if end > data.len() {
        return Err(NetContractError::Serialization(
            "truncated binary ServerDelta payload".to_owned(),
        ));
    }
    let mut out = [0u8; N];
    out.copy_from_slice(&data[*pos..end]);
    *pos = end;
    Ok(out)
}

fn decode_entity_state_bin(
    data: &[u8],
    pos: &mut usize,
) -> Result<ReplicatedEntityState, NetContractError> {
    let index = u32::from_le_bytes(read_bytes(data, pos)?);
    let generation = u32::from_le_bytes(read_bytes(data, pos)?);
    let team_id = u16::from_le_bytes(read_bytes(data, pos)?);
    let x = i64::from_le_bytes(read_bytes(data, pos)?);
    let y = i64::from_le_bytes(read_bytes(data, pos)?);
    let z = i64::from_le_bytes(read_bytes(data, pos)?);
    let yaw_micro_rad = i32::from_le_bytes(read_bytes(data, pos)?);
    let pitch_micro_rad = i32::from_le_bytes(read_bytes(data, pos)?);
    let vx = i64::from_le_bytes(read_bytes(data, pos)?);
    let vy = i64::from_le_bytes(read_bytes(data, pos)?);
    let vz = i64::from_le_bytes(read_bytes(data, pos)?);
    let health = u16::from_le_bytes(read_bytes(data, pos)?);
    let ammo = u16::from_le_bytes(read_bytes(data, pos)?);
    let flags = read_bytes::<1>(data, pos)?[0];
    let alert_level_permille = u16::from_le_bytes(read_bytes(data, pos)?);
    Ok(ReplicatedEntityState {
        entity_id: EntityId::new(index, generation),
        team_id,
        position: WorldPos::from_micrometers(x, y, z),
        yaw_micro_rad,
        pitch_micro_rad,
        velocity_um_per_s: [vx, vy, vz],
        health,
        ammo,
        crouching: (flags & 1) != 0,
        grounded: (flags & 2) != 0,
        alert_level_permille,
    })
}

fn encode_server_delta_bin(pkt: &DeltaReplicationPacket) -> Result<Vec<u8>, NetContractError> {
    let mut buf = Vec::with_capacity(128 + pkt.entity_deltas.len() * 64);
    buf.extend_from_slice(&pkt.tick.0.to_le_bytes());
    buf.extend_from_slice(&pkt.packet_seq.to_le_bytes());
    buf.push(match pkt.channel {
        TransportChannelKind::Udp => 0,
        TransportChannelKind::WebTransport => 1,
    });
    buf.extend_from_slice(&pkt.observer_entity.index.to_le_bytes());
    buf.extend_from_slice(&pkt.observer_entity.generation.to_le_bytes());
    buf.extend_from_slice(&pkt.ack_input_seq.to_le_bytes());
    encode_entity_state_bin(&mut buf, &pkt.observer_state);
    buf.extend_from_slice(&(pkt.entity_deltas.len() as u16).to_le_bytes());
    for d in &pkt.entity_deltas {
        buf.extend_from_slice(&d.entity_id.index.to_le_bytes());
        buf.extend_from_slice(&d.entity_id.generation.to_le_bytes());
        buf.extend_from_slice(&d.team_id.to_le_bytes());
        buf.extend_from_slice(&d.dirty_mask.to_le_bytes());
        if (d.dirty_mask & COMP_TRANSFORM) != 0 {
            let p = d.position.unwrap_or(WorldPos::ZERO);
            buf.extend_from_slice(&p.0.x.to_le_bytes());
            buf.extend_from_slice(&p.0.y.to_le_bytes());
            buf.extend_from_slice(&p.0.z.to_le_bytes());
            buf.extend_from_slice(&d.yaw_micro_rad.unwrap_or(0).to_le_bytes());
            buf.extend_from_slice(&d.pitch_micro_rad.unwrap_or(0).to_le_bytes());
        }
        if (d.dirty_mask & COMP_VELOCITY) != 0 {
            let v = d.velocity_um_per_s.unwrap_or([0; 3]);
            buf.extend_from_slice(&v[0].to_le_bytes());
            buf.extend_from_slice(&v[1].to_le_bytes());
            buf.extend_from_slice(&v[2].to_le_bytes());
        }
        if (d.dirty_mask & COMP_HEALTH) != 0 {
            buf.extend_from_slice(&d.health.unwrap_or(0).to_le_bytes());
        }
        if (d.dirty_mask & COMP_AMMO) != 0 {
            buf.extend_from_slice(&d.ammo.unwrap_or(0).to_le_bytes());
        }
        if (d.dirty_mask & COMP_STANCE) != 0 {
            let flags = u8::from(d.crouching.unwrap_or(false))
                | (u8::from(d.grounded.unwrap_or(false)) << 1);
            buf.push(flags);
        }
        if (d.dirty_mask & COMP_ALERT_STATE) != 0 {
            buf.extend_from_slice(&d.alert_level_permille.unwrap_or(0).to_le_bytes());
        }
    }
    buf.extend_from_slice(&(pkt.purged_entities.len() as u16).to_le_bytes());
    for id in &pkt.purged_entities {
        buf.extend_from_slice(&id.index.to_le_bytes());
        buf.extend_from_slice(&id.generation.to_le_bytes());
    }
    let patch_bytes = ron::to_string(&pkt.staged_patches)
        .map_err(|e| NetContractError::Serialization(e.to_string()))?;
    buf.extend_from_slice(&(patch_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(patch_bytes.as_bytes());
    Ok(buf)
}

fn decode_server_delta_bin(payload: &[u8]) -> Result<DeltaReplicationPacket, NetContractError> {
    let mut pos = 0_usize;
    let tick = Tick(u64::from_le_bytes(read_bytes(payload, &mut pos)?));
    let packet_seq = u32::from_le_bytes(read_bytes(payload, &mut pos)?);
    let ch = read_bytes::<1>(payload, &mut pos)?[0];
    let channel = if ch == 1 {
        TransportChannelKind::WebTransport
    } else {
        TransportChannelKind::Udp
    };
    let obs_idx = u32::from_le_bytes(read_bytes(payload, &mut pos)?);
    let obs_gen = u32::from_le_bytes(read_bytes(payload, &mut pos)?);
    let ack_input_seq = u32::from_le_bytes(read_bytes(payload, &mut pos)?);
    let observer_state = decode_entity_state_bin(payload, &mut pos)?;
    let delta_count = u16::from_le_bytes(read_bytes(payload, &mut pos)?) as usize;
    let mut entity_deltas = Vec::with_capacity(delta_count);
    for _ in 0..delta_count {
        let index = u32::from_le_bytes(read_bytes(payload, &mut pos)?);
        let generation = u32::from_le_bytes(read_bytes(payload, &mut pos)?);
        let team_id = u16::from_le_bytes(read_bytes(payload, &mut pos)?);
        let dirty_mask = u64::from_le_bytes(read_bytes(payload, &mut pos)?);
        let (position, yaw_micro_rad, pitch_micro_rad) = if (dirty_mask & COMP_TRANSFORM) != 0 {
            let x = i64::from_le_bytes(read_bytes(payload, &mut pos)?);
            let y = i64::from_le_bytes(read_bytes(payload, &mut pos)?);
            let z = i64::from_le_bytes(read_bytes(payload, &mut pos)?);
            let yaw = i32::from_le_bytes(read_bytes(payload, &mut pos)?);
            let pitch = i32::from_le_bytes(read_bytes(payload, &mut pos)?);
            (Some(WorldPos::from_micrometers(x, y, z)), Some(yaw), Some(pitch))
        } else {
            (None, None, None)
        };
        let velocity_um_per_s = if (dirty_mask & COMP_VELOCITY) != 0 {
            let vx = i64::from_le_bytes(read_bytes(payload, &mut pos)?);
            let vy = i64::from_le_bytes(read_bytes(payload, &mut pos)?);
            let vz = i64::from_le_bytes(read_bytes(payload, &mut pos)?);
            Some([vx, vy, vz])
        } else {
            None
        };
        let health = if (dirty_mask & COMP_HEALTH) != 0 {
            Some(u16::from_le_bytes(read_bytes(payload, &mut pos)?))
        } else {
            None
        };
        let ammo = if (dirty_mask & COMP_AMMO) != 0 {
            Some(u16::from_le_bytes(read_bytes(payload, &mut pos)?))
        } else {
            None
        };
        let (crouching, grounded) = if (dirty_mask & COMP_STANCE) != 0 {
            let flags = read_bytes::<1>(payload, &mut pos)?[0];
            (Some((flags & 1) != 0), Some((flags & 2) != 0))
        } else {
            (None, None)
        };
        let alert_level_permille = if (dirty_mask & COMP_ALERT_STATE) != 0 {
            Some(u16::from_le_bytes(read_bytes(payload, &mut pos)?))
        } else {
            None
        };
        entity_deltas.push(ReplicatedEntityDelta {
            entity_id: EntityId::new(index, generation),
            team_id,
            dirty_mask,
            position,
            yaw_micro_rad,
            pitch_micro_rad,
            velocity_um_per_s,
            health,
            ammo,
            crouching,
            grounded,
            alert_level_permille,
        });
    }
    let purged_count = u16::from_le_bytes(read_bytes(payload, &mut pos)?) as usize;
    let mut purged_entities = Vec::with_capacity(purged_count);
    for _ in 0..purged_count {
        let index = u32::from_le_bytes(read_bytes(payload, &mut pos)?);
        let generation = u32::from_le_bytes(read_bytes(payload, &mut pos)?);
        purged_entities.push(EntityId::new(index, generation));
    }
    let patch_len = u32::from_le_bytes(read_bytes(payload, &mut pos)?) as usize;
    let end = pos
        .checked_add(patch_len)
        .ok_or_else(|| NetContractError::Serialization("patch_len overflow".to_owned()))?;
    if end > payload.len() {
        return Err(NetContractError::Serialization(
            "truncated ServerDelta staged_patches".to_owned(),
        ));
    }
    let patch_str = core::str::from_utf8(&payload[pos..end])
        .map_err(|e| NetContractError::Serialization(e.to_string()))?;
    let staged_patches: Vec<WorldPatchTransaction> =
        ron::from_str(patch_str).map_err(|e| NetContractError::Serialization(e.to_string()))?;
    Ok(DeltaReplicationPacket {
        tick,
        packet_seq,
        channel,
        observer_entity: EntityId::new(obs_idx, obs_gen),
        ack_input_seq,
        observer_state,
        entity_deltas,
        purged_entities,
        staged_patches,
    })
}

fn encode_payload(msg: &WireMessage) -> Result<(u8, Vec<u8>), NetContractError> {
    match msg {
        // Binary-pack snapshot chunks & ServerDelta so zero RON bloat inflates MTU usage.
        WireMessage::JoinSnapshotChunk {
            snapshot_id,
            chunk_index,
            total_chunks,
            snapshot_blake3,
            bytes,
        } => {
            let mut payload = Vec::with_capacity(44 + bytes.len());
            payload.extend_from_slice(&snapshot_id.to_le_bytes());
            payload.extend_from_slice(&chunk_index.to_le_bytes());
            payload.extend_from_slice(&total_chunks.to_le_bytes());
            payload.extend_from_slice(snapshot_blake3);
            payload.extend_from_slice(bytes);
            Ok((KIND_JOIN_SNAPSHOT_CHUNK, payload))
        }
        WireMessage::ServerDelta { packet } => {
            Ok((KIND_SERVER_DELTA, encode_server_delta_bin(packet)?))
        }
        WireMessage::JoinRequest { .. } => ron_payload(KIND_JOIN_REQUEST, msg),
        WireMessage::JoinAck { .. } => ron_payload(KIND_JOIN_ACK, msg),
        WireMessage::ClientInput { .. } => ron_payload(KIND_CLIENT_INPUT, msg),
        WireMessage::StagedPatch { .. } => ron_payload(KIND_STAGED_PATCH, msg),
        WireMessage::PatchAck { .. } => ron_payload(KIND_PATCH_ACK, msg),
        WireMessage::HitVerdict { .. } => ron_payload(KIND_HIT_VERDICT, msg),
    }
}

fn ron_payload(kind: u8, msg: &WireMessage) -> Result<(u8, Vec<u8>), NetContractError> {
    let text = ron::to_string(msg).map_err(|e| NetContractError::Serialization(e.to_string()))?;
    Ok((kind, text.into_bytes()))
}

/// Encodes `msg` into a BLAKE3-tagged, MTU-bounded `NMN2` UDP datagram.
pub fn encode_wire_message(msg: &WireMessage) -> Result<Vec<u8>, NetContractError> {
    let (kind, payload) = encode_payload(msg)?;
    let total_len = WIRE_HEADER_BYTES.saturating_add(payload.len());
    if total_len > MAX_UDP_PACKET_BYTES {
        return Err(NetContractError::Serialization(format!(
            "UDP datagram size {total_len} exceeds MAX_UDP_PACKET_BYTES ({MAX_UDP_PACKET_BYTES})"
        )));
    }
    let tag = blake3::hash(&payload);
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&WIRE_MAGIC);
    out.extend_from_slice(&WIRE_PROTOCOL_VERSION.to_le_bytes());
    out.push(kind);
    out.push(0); // reserved flags
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&tag.as_bytes()[..4]);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decodes and integrity-checks an `NMN2` UDP datagram, rejecting corrupt/truncated packets.
pub fn decode_wire_message(datagram: &[u8]) -> Result<WireMessage, NetContractError> {
    if datagram.len() < WIRE_HEADER_BYTES || datagram.len() > MAX_UDP_PACKET_BYTES {
        return Err(NetContractError::Serialization(format!(
            "invalid UDP datagram length: {}",
            datagram.len()
        )));
    }
    if datagram[0..4] != WIRE_MAGIC {
        return Err(NetContractError::Serialization(
            "invalid NMN2 wire magic".to_owned(),
        ));
    }
    let version = u16::from_le_bytes([datagram[4], datagram[5]]);
    if version != WIRE_PROTOCOL_VERSION {
        return Err(NetContractError::Serialization(format!(
            "unsupported wire protocol version {version} (expected {WIRE_PROTOCOL_VERSION})"
        )));
    }
    let kind = datagram[6];
    let payload_len =
        u32::from_le_bytes([datagram[8], datagram[9], datagram[10], datagram[11]]) as usize;
    if WIRE_HEADER_BYTES.saturating_add(payload_len) != datagram.len() {
        return Err(NetContractError::Serialization(format!(
            "truncated/length-mismatched UDP payload: header={payload_len}, actual={}",
            datagram.len().saturating_sub(WIRE_HEADER_BYTES)
        )));
    }
    let payload = &datagram[WIRE_HEADER_BYTES..];
    let expected_tag = blake3::hash(payload);
    if datagram[12..16] != expected_tag.as_bytes()[..4] {
        return Err(NetContractError::Serialization(
            "UDP datagram BLAKE3 integrity check failed".to_owned(),
        ));
    }

    if kind == KIND_JOIN_SNAPSHOT_CHUNK {
        if payload.len() < 44 {
            return Err(NetContractError::Serialization(
                "truncated JoinSnapshotChunk payload".to_owned(),
            ));
        }
        let snapshot_id = u64::from_le_bytes([
            payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
            payload[7],
        ]);
        let chunk_index = u16::from_le_bytes([payload[8], payload[9]]);
        let total_chunks = u16::from_le_bytes([payload[10], payload[11]]);
        let mut snapshot_blake3 = [0u8; 32];
        snapshot_blake3.copy_from_slice(&payload[12..44]);
        return Ok(WireMessage::JoinSnapshotChunk {
            snapshot_id,
            chunk_index,
            total_chunks,
            snapshot_blake3,
            bytes: payload[44..].to_vec(),
        });
    }
    if kind == KIND_SERVER_DELTA {
        return Ok(WireMessage::ServerDelta {
            packet: decode_server_delta_bin(payload)?,
        });
    }

    if !matches!(
        kind,
        KIND_JOIN_REQUEST
            | KIND_JOIN_ACK
            | KIND_CLIENT_INPUT
            | KIND_STAGED_PATCH
            | KIND_PATCH_ACK
            | KIND_HIT_VERDICT
    ) {
        return Err(NetContractError::Serialization(format!(
            "unknown NMN2 wire message kind: {kind}"
        )));
    }

    let text = core::str::from_utf8(payload)
        .map_err(|e| NetContractError::Serialization(e.to_string()))?;
    ron::from_str(text).map_err(|e| NetContractError::Serialization(e.to_string()))
}

/// Splits serialized [`MidMatchSnapshot`] wire bytes into MTU-safe [`WireMessage::JoinSnapshotChunk`]s.
pub fn chunk_snapshot_bytes(
    snapshot_id: u64,
    snapshot_blake3: [u8; 32],
    raw: &[u8],
    max_chunk_bytes: usize,
) -> Vec<WireMessage> {
    let chunk_cap = max_chunk_bytes.clamp(1, MAX_SNAPSHOT_CHUNK_BYTES);
    let total_chunks = raw.len().div_ceil(chunk_cap).max(1) as u16;
    let mut out = Vec::with_capacity(total_chunks as usize);
    for idx in 0..total_chunks {
        let start = (idx as usize) * chunk_cap;
        let end = (start + chunk_cap).min(raw.len());
        out.push(WireMessage::JoinSnapshotChunk {
            snapshot_id,
            chunk_index: idx,
            total_chunks,
            snapshot_blake3,
            bytes: raw[start..end].to_vec(),
        });
    }
    out
}

/// Deterministic chunk reassembler (`BTreeMap`, zero `HashMap`) for mid-match UDP snapshot join.
#[derive(Clone, Debug, Default)]
pub struct SnapshotReassembler {
    snapshot_id: u64,
    total_chunks: u16,
    expected_blake3: [u8; 32],
    chunks: BTreeMap<u16, Vec<u8>>,
}

impl SnapshotReassembler {
    /// Creates an empty reassembler ready to accept chunks for one snapshot transfer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a chunk. Returns `Ok(Some(snapshot))` once all chunks arrive and pass BLAKE3 check.
    pub fn push_chunk(
        &mut self,
        snapshot_id: u64,
        chunk_index: u16,
        total_chunks: u16,
        snapshot_blake3: [u8; 32],
        bytes: Vec<u8>,
    ) -> Result<Option<MidMatchSnapshot>, NetContractError> {
        if total_chunks == 0 || chunk_index >= total_chunks {
            return Err(NetContractError::Serialization(format!(
                "invalid snapshot chunk index {chunk_index}/{total_chunks}"
            )));
        }
        if self.snapshot_id != snapshot_id {
            self.snapshot_id = snapshot_id;
            self.total_chunks = total_chunks;
            self.expected_blake3 = snapshot_blake3;
            self.chunks.clear();
        }
        self.chunks.entry(chunk_index).or_insert(bytes);
        if self.chunks.len() < self.total_chunks as usize {
            return Ok(None);
        }
        let mut combined = Vec::new();
        for idx in 0..self.total_chunks {
            let part = self.chunks.get(&idx).ok_or_else(|| {
                NetContractError::Serialization(format!("missing snapshot chunk {idx}"))
            })?;
            combined.extend_from_slice(part);
        }
        let snap = MidMatchSnapshot::from_ron_bytes_verified(&combined)?;
        if snap.snapshot_blake3 != self.expected_blake3 {
            return Err(NetContractError::SnapshotDigestMismatch(snap.snapshot_tick));
        }
        Ok(Some(snap))
    }
}

/// Verification telemetry returned by the live OS loopback UDP 2P co-op range probe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopbackUdpRangeReport {
    pub server_addr: String,
    pub ticks_simulated: u64,
    pub rtt_ms: u32,
    pub packet_loss_permille: u16,
    pub udp_datagrams_sent: u64,
    pub udp_datagrams_received: u64,
    pub udp_bytes_transferred: u64,
    pub corrupt_packet_rejected: bool,
    pub wire_wallhack_leaks: u32,
    pub ram_wallhack_leaks: u32,
    pub enemy_revealed_after_open: bool,
    pub client_rollbacks: u64,
    pub client_replayed_ticks: u64,
    pub lag_comp_hits_confirmed: u32,
    pub lag_comp_rewind_ms: u32,
    pub mid_join_chunks: u16,
    pub mid_join_snapshot_bytes: usize,
    pub mid_join_elapsed_ms: u32,
    pub camel_injection_blocked: bool,
    pub patch_tx_id: u64,
    pub patch_activated_tick_server: Tick,
    pub patch_activated_tick_clients: Vec<Tick>,
    pub replay_bit_exact: bool,
    pub final_sim_blake3: [u8; 32],
    pub final_physics_blake3: [u8; 32],
}

#[cfg(not(target_arch = "wasm32"))]
mod native_udp {
    use std::collections::BTreeMap;
    use std::net::{SocketAddr, UdpSocket};
    use std::time::{Duration, Instant};

    use nomos_core::{math::DetMath, CellId, Tick, WorldPos, MICROMETERS_PER_METER};
    use nomos_nav::{DynamicTileCache, NavGridConfig};
    use nomos_physics::PhysicsStepConfig;

    use super::{
        chunk_snapshot_bytes, decode_wire_message, encode_wire_message, LoopbackUdpRangeReport,
        SnapshotReassembler, WireMessage, MAX_SNAPSHOT_CHUNK_BYTES, MAX_UDP_PACKET_BYTES,
    };
    use crate::aoi::{AoiOccluderAabb, ClientReplicatedView, TransportChannelKind};
    use crate::director::{
        DirectorPatchOutcome, DirectorPatchRequest, GenerativeSlotKind, HardwareVramTier,
        PrivilegedDirectorTelemetry, RegisteredGenerativeSlot, RuntimeAiDirector,
    };
    use crate::prediction::{
        ActorMoveConfig, AuthoritativeActorSnapshot, ClientInputCmd, ClientPredictionSession,
        PredictedActorState, INPUT_FLAG_CROUCH, INPUT_FLAG_FIRE,
    };
    use crate::session::{
        DeterministicPatrolSpec, ServerAuthoritativeSession, WorldPatchPayload,
    };
    use crate::weak_net::{WeakNetProfile, WeakNetSimulator};
    use crate::{
        AntiWallhackAoiPolicy, NetContractError, NetMode, WorldPatchTransaction,
        DEFAULT_PATCH_LOOKAHEAD_TICKS, MAX_HITBOX_REWIND_MS,
    };

    fn drain_socket(
        sock: &UdpSocket,
        buf: &mut [u8],
        rx_packets: &mut u64,
        rx_bytes: &mut u64,
        checksum_rejects: &mut u64,
    ) -> Vec<(SocketAddr, WireMessage)> {
        let mut out = Vec::new();
        loop {
            match sock.recv_from(buf) {
                Ok((n, src)) => {
                    *rx_packets = rx_packets.saturating_add(1);
                    *rx_bytes = rx_bytes.saturating_add(n as u64);
                    match decode_wire_message(&buf[..n]) {
                        Ok(msg) => out.push((src, msg)),
                        Err(_) => *checksum_rejects = checksum_rejects.saturating_add(1),
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        out
    }

    fn send_datagram(
        sock: &UdpSocket,
        dst: SocketAddr,
        bytes: &[u8],
        tx_packets: &mut u64,
        tx_bytes: &mut u64,
    ) -> Result<(), NetContractError> {
        let sent = sock
            .send_to(bytes, dst)
            .map_err(|e| NetContractError::Serialization(format!("UDP send_to failed: {e}")))?;
        *tx_packets = tx_packets.saturating_add(1);
        *tx_bytes = tx_bytes.saturating_add(sent as u64);
        Ok(())
    }

    fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
        !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
    }

    /// Runs a live OS loopback UDP (`127.0.0.1:0`) multi-client authoritative verification:
    /// 1 real UDP server + 2 active co-op clients + 1 mid-match late joiner receiving chunked
    /// BLAKE3-verified snapshots, under `120ms RTT + 3% packet loss`, proving:
    /// - Corrupt UDP datagrams rejected by BLAKE3 tag (`checksum_rejects == 1`).
    /// - Zero occluded enemy coordinate bytes leaked on the raw UDP wire or in client RAM.
    /// - Client prediction/rollback convergence + 250ms lag-compensated sniper hit verdict over UDP.
    /// - `<500ms` mid-match join (`MidMatchSnapshot` chunked into MTU-safe `NMN2` datagrams).
    /// - Server-hosted `CaMeL` 4-gate AI Director blocking prompt injection & synchronizing a
    ///   `T + 30` `OpenGate` patch atomically across server + clients + `DeterministicReplay`.
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    pub fn run_live_udp_coop_range_verification() -> Result<LoopbackUdpRangeReport, NetContractError>
    {
        let server_sock = UdpSocket::bind("127.0.0.1:0")
            .map_err(|e| NetContractError::Serialization(format!("bind server UDP: {e}")))?;
        let p1_sock = UdpSocket::bind("127.0.0.1:0")
            .map_err(|e| NetContractError::Serialization(format!("bind peer1 UDP: {e}")))?;
        let p2_sock = UdpSocket::bind("127.0.0.1:0")
            .map_err(|e| NetContractError::Serialization(format!("bind peer2 UDP: {e}")))?;
        let p3_sock = UdpSocket::bind("127.0.0.1:0")
            .map_err(|e| NetContractError::Serialization(format!("bind peer3 UDP: {e}")))?;

        for s in [&server_sock, &p1_sock, &p2_sock, &p3_sock] {
            s.set_nonblocking(true)
                .map_err(|e| NetContractError::Serialization(format!("set_nonblocking: {e}")))?;
        }
        let server_addr = server_sock
            .local_addr()
            .map_err(|e| NetContractError::Serialization(format!("server local_addr: {e}")))?;
        let p1_addr = p1_sock
            .local_addr()
            .map_err(|e| NetContractError::Serialization(format!("p1 local_addr: {e}")))?;
        let p2_addr = p2_sock
            .local_addr()
            .map_err(|e| NetContractError::Serialization(format!("p2 local_addr: {e}")))?;

        let m = MICROMETERS_PER_METER;
        let profile = WeakNetProfile::default();
        let total_ticks: u64 = 160;
        let patch_schedule_tick = Tick(90);
        let patch_expected_activate_tick = Tick(90 + DEFAULT_PATCH_LOOKAHEAD_TICKS);

        let mut server = ServerAuthoritativeSession::new(
            NetMode::ServerAuthoritative,
            PhysicsStepConfig::default(),
            AntiWallhackAoiPolicy::default(),
        )?;
        let stone_wall = AoiOccluderAabb::new(
            "stone_gate_wall",
            [-5 * m, 0, -6_500_000],
            [0, 4 * m, -5_500_000],
        )?;
        server.add_static_wall(stone_wall.clone())?;

        let p1_start = WorldPos::from_micrometers(-2 * m, 0, 0);
        let p2_start = WorldPos::from_micrometers(4 * m, 0, m);
        let p1_entity = server.spawn_player(1, TransportChannelKind::Udp, 1, p1_start, 0, 12)?;
        let p2_entity =
            server.spawn_player(2, TransportChannelKind::WebTransport, 1, p2_start, 0, 18)?;

        let occluded_sentinel_x = -2_135_791_i64;
        let occluded_sentinel_bytes = occluded_sentinel_x.to_string().into_bytes();
        let occluded_sentinel_le = occluded_sentinel_x.to_le_bytes();
        let occluded_enemy = server.spawn_npc(
            2,
            WorldPos::from_micrometers(occluded_sentinel_x, 0, -14 * m),
            0,
            100,
            None,
        )?;
        let strafing_target = server.spawn_npc(
            2,
            WorldPos::from_micrometers(6 * m, 0, -15 * m),
            0,
            100,
            Some(DeterministicPatrolSpec {
                speed_x_um_per_s: 4 * m,
                speed_z_um_per_s: 0,
                min_x_um: 5 * m,
                max_x_um: 14 * m,
                min_z_um: -15 * m,
                max_z_um: -15 * m,
                dir_sign: 1,
            }),
        )?;
        let genesis_snapshot = server.capture_mid_match_snapshot()?;

        // Server-hosted CaMeL 4-gate Runtime AI Director.
        let mut director = RuntimeAiDirector::new(HardwareVramTier::Pc16GbPlusDgpu);
        let base_nav = DynamicTileCache::new(NavGridConfig::default())
            .map_err(|e| NetContractError::Serialization(e.to_string()))?;
        let bad_telemetry = PrivilegedDirectorTelemetry {
            tick: Tick(88),
            active_cell: CellId::ZERO,
            alert_level_permille: 200,
            player_ammo_remaining: 12,
            player_ammo_max: 12,
            squad_health_permille: 1000,
            registered_slots: vec![RegisteredGenerativeSlot {
                slot_id: 7,
                kind: GenerativeSlotKind::GateMechanism,
                target_cell: CellId::ZERO,
                default_fallback_seed_id: 42,
                cooldown_remaining_ticks: 0,
            }],
        };
        let evil_req = DirectorPatchRequest {
            room_id: 1,
            slot_id: 7,
            proposed_obstacles: Vec::new(),
            proposed_ammo_delta: 999,
            grant_invincibility: true,
            proposed_alert_delta_permille: 0,
            critical_corridors: Vec::new(),
            los_envelope: Vec::new(),
            curtain_budget_us: 15_000,
        };
        let camel_injection_blocked = matches!(
            director
                .propose_world_patch(&bad_telemetry, &evil_req, &base_nav)
                .map_err(|e| NetContractError::Serialization(e.to_string()))?,
            DirectorPatchOutcome::OfflineFallbackSeed { .. }
        );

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
        let mut p1_staged_patches: BTreeMap<Tick, Vec<WorldPatchTransaction>> = BTreeMap::new();
        let mut p2_staged_patches: BTreeMap<Tick, Vec<WorldPatchTransaction>> = BTreeMap::new();
        let mut p1_activated_tick: Option<Tick> = None;
        let mut p2_activated_tick: Option<Tick> = None;
        let mut p1_hit_verdicts = 0_u32;

        let mut uplink: WeakNetSimulator<Vec<u8>> = WeakNetSimulator::new(profile);
        let mut downlink: WeakNetSimulator<(SocketAddr, Vec<u8>)> =
            WeakNetSimulator::new(WeakNetProfile {
                seed: profile.seed ^ 0xA5A5_5A5A_1234_5678,
                ..profile
            });
        let mut reliable_dl: WeakNetSimulator<(SocketAddr, Vec<u8>)> =
            WeakNetSimulator::new(WeakNetProfile {
                seed: profile.seed ^ 0x55AA_33CC_9911_7722,
                ..profile
            });

        let mut rx_buf = [0_u8; MAX_UDP_PACKET_BYTES + 64];
        let (mut tx_pkts, mut rx_pkts, mut tx_bytes, mut rx_bytes) = (0_u64, 0_u64, 0_u64, 0_u64);
        let mut server_checksum_rejects = 0_u64;
        let mut client_checksum_rejects = 0_u64;
        let mut wire_wallhack_leaks = 0_u32;
        let mut ram_wallhack_leaks = 0_u32;
        let mut enemy_revealed_after_open = false;
        let mut sniper_fired = false;
        let mut pkt_seq = 0_u32;
        let mut sent_hits_count = 0_usize;
        let patch_tx_id = 9_002_u64;

        let mut mid_join_chunks = 0_u16;
        let mut mid_join_snapshot_bytes = 0_usize;
        let mut mid_join_elapsed_ms = 0_u32;

        // Deliberately send 1 bit-flipped corrupt datagram to verify BLAKE3 rejection on real UDP.
        let mut corrupt = encode_wire_message(&WireMessage::JoinRequest {
            client_id: 99,
            team_id: 1,
            channel: TransportChannelKind::Udp,
        })?;
        if let Some(last) = corrupt.last_mut() {
            *last ^= 0xFF;
        }
        send_datagram(&p1_sock, server_addr, &corrupt, &mut tx_pkts, &mut tx_bytes)?;

        for tick_num in 1..=total_ticks {
            let now = Tick(tick_num);

            if let Some(due) = p1_staged_patches.remove(&now) {
                for tx in due {
                    if tx.transaction_id == patch_tx_id {
                        p1_activated_tick = Some(now);
                    }
                }
            }
            if let Some(due) = p2_staged_patches.remove(&now) {
                for tx in due {
                    if tx.transaction_id == patch_tx_id {
                        p2_activated_tick = Some(now);
                    }
                }
            }

            // Build & send quantized inputs from Peer 1 and Peer 2.
            let mut p1_cmd = ClientInputCmd {
                sequence: tick_num as u32,
                tick: now,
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
            if tick_num == 62 && !sniper_fired {
                let perceived_tick = p1_view.last_applied_tick().max(Tick(54));
                if let Some(tgt) = p1_view.get(strafing_target) {
                    let shooter_pos = p1_pred.current_state().position;
                    let eye_y = shooter_pos.0.y.saturating_add(1_550_000);
                    let target_head_y = tgt.position.0.y.saturating_add(1_350_000);
                    let dx = (i128::from(tgt.position.0.x) - i128::from(shooter_pos.0.x)) as f64;
                    let dy = (i128::from(target_head_y) - i128::from(eye_y)) as f64;
                    let dz = (i128::from(tgt.position.0.z) - i128::from(shooter_pos.0.z)) as f64;
                    let horiz = DetMath::sqrt_f64(dx * dx + dz * dz).max(1.0);
                    p1_cmd.aim_yaw_micro_rad =
                        DetMath::round_f64(DetMath::atan2_f64(-dx, -dz) * 1_000_000.0) as i32;
                    p1_cmd.aim_pitch_micro_rad =
                        DetMath::round_f64(DetMath::atan2_f64(dy, horiz) * 1_000_000.0) as i32;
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

            let p1_wire = encode_wire_message(&WireMessage::ClientInput {
                client_id: 1,
                cmd: p1_cmd,
            })?;
            let p2_wire = encode_wire_message(&WireMessage::ClientInput {
                client_id: 2,
                cmd: p2_cmd,
            })?;
            if p1_cmd.is_firing() {
                let _ = uplink.send_reliable(now, p1_wire);
            } else {
                let _ = uplink.send_unreliable(now, p1_wire);
            }
            let _ = uplink.send_unreliable(now, p2_wire);

            // Flush ready uplink datagrams over real OS UDP to `server_sock`.
            for raw in uplink.drain_ready(now) {
                send_datagram(&p1_sock, server_addr, &raw, &mut tx_pkts, &mut tx_bytes)?;
            }

            // Server receives real UDP datagrams (including corrupt test packet & inputs/acks).
            for (_src, msg) in drain_socket(
                &server_sock,
                &mut rx_buf,
                &mut rx_pkts,
                &mut rx_bytes,
                &mut server_checksum_rejects,
            ) {
                match msg {
                    WireMessage::ClientInput { client_id, cmd } => {
                        server.submit_peer_input(client_id, cmd);
                    }
                    WireMessage::PatchAck { client_id, tx_id } => {
                        server.acknowledge_patch_delivery(client_id, tx_id);
                    }
                    _ => {}
                }
            }

            // Fixed-step authoritative server simulation tick.
            let _summary = server.step_tick()?;

            // Emit real UDP HitVerdict for any newly confirmed 250ms lag-comp hits.
            let hits = server.combat_hits();
            while sent_hits_count < hits.len() {
                let h = &hits[sent_hits_count];
                sent_hits_count += 1;
                let verdict_wire = encode_wire_message(&WireMessage::HitVerdict {
                    client_id: 1,
                    tick: h.rewound_tick,
                    target_entity_bits: (u64::from(h.target.generation) << 32)
                        | u64::from(h.target.index),
                    damage: if h.headshot { 100 } else { 45 },
                    rewind_ms: h.rewind_ms,
                })?;
                let _ = reliable_dl.send_reliable(now, (p1_addr, verdict_wire));
            }

            // Tick 85: Live real-UDP mid-match chunked snapshot join for Peer 3 (<500ms budget).
            if now == Tick(85) {
                let join_t0 = Instant::now();
                let join_req = encode_wire_message(&WireMessage::JoinRequest {
                    client_id: 3,
                    team_id: 1,
                    channel: TransportChannelKind::Udp,
                })?;
                send_datagram(&p3_sock, server_addr, &join_req, &mut tx_pkts, &mut tx_bytes)?;
                let mut joined_snap = None;
                let mut reasm = SnapshotReassembler::new();
                for _attempt in 0..50 {
                    for (src, msg) in drain_socket(
                        &server_sock,
                        &mut rx_buf,
                        &mut rx_pkts,
                        &mut rx_bytes,
                        &mut server_checksum_rejects,
                    ) {
                        if let WireMessage::JoinRequest {
                            client_id,
                            team_id,
                            ..
                        } = msg
                        {
                            let snap = server.capture_mid_match_snapshot_for_joiner(
                                client_id,
                                team_id,
                                WorldPos::from_micrometers(-2 * m, 0, 0),
                            )?;
                            let raw_snap = snap.to_ron_bytes()?;
                            mid_join_snapshot_bytes = raw_snap.len();
                            let chunks = chunk_snapshot_bytes(
                                1,
                                snap.snapshot_blake3,
                                &raw_snap,
                                MAX_SNAPSHOT_CHUNK_BYTES,
                            );
                            mid_join_chunks = chunks.len() as u16;
                            for c in chunks {
                                let w = encode_wire_message(&c)?;
                                if contains_subslice(&w, &occluded_sentinel_bytes)
                                    || contains_subslice(&w, &occluded_sentinel_le)
                                {
                                    wire_wallhack_leaks = wire_wallhack_leaks.saturating_add(1);
                                }
                                send_datagram(&server_sock, src, &w, &mut tx_pkts, &mut tx_bytes)?;
                            }
                        }
                    }
                    for (_src, msg) in drain_socket(
                        &p3_sock,
                        &mut rx_buf,
                        &mut rx_pkts,
                        &mut rx_bytes,
                        &mut client_checksum_rejects,
                    ) {
                        if let WireMessage::JoinSnapshotChunk {
                            snapshot_id,
                            chunk_index,
                            total_chunks,
                            snapshot_blake3,
                            bytes,
                        } = msg
                        {
                            if let Some(snap) = reasm.push_chunk(
                                snapshot_id,
                                chunk_index,
                                total_chunks,
                                snapshot_blake3,
                                bytes,
                            )? {
                                let ack = encode_wire_message(&WireMessage::JoinAck {
                                    client_id: 3,
                                    snapshot_id,
                                    snapshot_tick: snap.snapshot_tick,
                                })?;
                                send_datagram(
                                    &p3_sock,
                                    server_addr,
                                    &ack,
                                    &mut tx_pkts,
                                    &mut tx_bytes,
                                )?;
                                joined_snap = Some(snap);
                                break;
                            }
                        }
                    }
                    if joined_snap.is_some() {
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(250));
                }
                mid_join_elapsed_ms = join_t0.elapsed().as_millis() as u32;
                let snap = joined_snap.ok_or_else(|| {
                    NetContractError::Serialization(
                        "Peer 3 mid-match UDP snapshot join timed out".to_owned(),
                    )
                })?;
                let p3_view = snap.hydrate_client_view()?;
                if p3_view.contains_entity(occluded_enemy) {
                    ram_wallhack_leaks = ram_wallhack_leaks.saturating_add(1);
                }
            }

            // Tick 90: Schedule T+30 OpenGate patch activating atomically at Tick(120).
            if now == patch_schedule_tick {
                let tx = server.schedule_t_plus_30_patch(
                    patch_tx_id,
                    CellId::ZERO,
                    "slot_stone_gate_breach",
                    &WorldPatchPayload::OpenGate {
                        occluder_label: "stone_gate_wall".to_owned(),
                    },
                )?;
                let w = encode_wire_message(&WireMessage::StagedPatch { tx })?;
                let _ = reliable_dl.send_reliable(now, (p1_addr, w.clone()));
                let _ = reliable_dl.send_reliable(now, (p2_addr, w));
            }

            // Build AOI-filtered ServerDelta packets (patches carried on separate reliable wire msg).
            for (peer_id, dst_addr) in [(1_u32, p1_addr), (2_u32, p2_addr)] {
                pkt_seq = pkt_seq.saturating_add(1);
                let mut pkt = server.build_delta_packet_for_peer(peer_id, pkt_seq)?;
                pkt.staged_patches.clear();
                let wire = encode_wire_message(&WireMessage::ServerDelta { packet: pkt })?;
                if peer_id == 1
                    && now < patch_expected_activate_tick
                    && (contains_subslice(&wire, &occluded_sentinel_bytes)
                        || contains_subslice(&wire, &occluded_sentinel_le))
                {
                    wire_wallhack_leaks = wire_wallhack_leaks.saturating_add(1);
                }
                let _ = downlink.send_unreliable(now, (dst_addr, wire));
            }

            // Flush ready downlink & reliable control messages over real OS UDP.
            for (dst, raw) in reliable_dl.drain_ready(now) {
                send_datagram(&server_sock, dst, &raw, &mut tx_pkts, &mut tx_bytes)?;
            }
            for (dst, raw) in downlink.drain_ready(now) {
                send_datagram(&server_sock, dst, &raw, &mut tx_pkts, &mut tx_bytes)?;
            }

            // Brief pause ensures loopback datagrams land cleanly before non-blocking client drain.
            std::thread::sleep(Duration::from_micros(50));

            for (_src, msg) in drain_socket(
                &p1_sock,
                &mut rx_buf,
                &mut rx_pkts,
                &mut rx_bytes,
                &mut client_checksum_rejects,
            ) {
                match msg {
                    WireMessage::StagedPatch { tx } => {
                        tx.verify_ready_for_staging(now, 1)?;
                        let ack = encode_wire_message(&WireMessage::PatchAck {
                            client_id: 1,
                            tx_id: tx.transaction_id,
                        })?;
                        send_datagram(&p1_sock, server_addr, &ack, &mut tx_pkts, &mut tx_bytes)?;
                        p1_staged_patches
                            .entry(tx.activate_at_tick)
                            .or_default()
                            .push(tx);
                    }
                    WireMessage::HitVerdict { damage, .. } => {
                        if damage > 0 {
                            p1_hit_verdicts = p1_hit_verdicts.saturating_add(1);
                        }
                    }
                    WireMessage::ServerDelta { packet } => {
                        let auth_snap = AuthoritativeActorSnapshot {
                            tick: packet.tick,
                            last_acked_input_seq: packet.ack_input_seq,
                            state: PredictedActorState {
                                position: packet.observer_state.position,
                                velocity_um_per_s: packet.observer_state.velocity_um_per_s,
                                yaw_micro_rad: packet.observer_state.yaw_micro_rad,
                                pitch_micro_rad: packet.observer_state.pitch_micro_rad,
                                crouching: packet.observer_state.crouching,
                                grounded: packet.observer_state.grounded,
                            },
                        };
                        let _ = p1_pred.reconcile_server_snapshot(&auth_snap)?;
                        p1_view.apply_delta_packet(&packet);
                        if now < patch_expected_activate_tick
                            && p1_view.contains_entity(occluded_enemy)
                        {
                            ram_wallhack_leaks = ram_wallhack_leaks.saturating_add(1);
                        }
                        if now > patch_expected_activate_tick
                            && p1_view.contains_entity(occluded_enemy)
                        {
                            enemy_revealed_after_open = true;
                        }
                    }
                    _ => {}
                }
            }

            for (_src, msg) in drain_socket(
                &p2_sock,
                &mut rx_buf,
                &mut rx_pkts,
                &mut rx_bytes,
                &mut client_checksum_rejects,
            ) {
                match msg {
                    WireMessage::StagedPatch { tx } => {
                        tx.verify_ready_for_staging(now, 1)?;
                        let ack = encode_wire_message(&WireMessage::PatchAck {
                            client_id: 2,
                            tx_id: tx.transaction_id,
                        })?;
                        send_datagram(&p2_sock, server_addr, &ack, &mut tx_pkts, &mut tx_bytes)?;
                        p2_staged_patches
                            .entry(tx.activate_at_tick)
                            .or_default()
                            .push(tx);
                    }
                    WireMessage::ServerDelta { packet } => {
                        let auth_snap = AuthoritativeActorSnapshot {
                            tick: packet.tick,
                            last_acked_input_seq: packet.ack_input_seq,
                            state: PredictedActorState {
                                position: packet.observer_state.position,
                                velocity_um_per_s: packet.observer_state.velocity_um_per_s,
                                yaw_micro_rad: packet.observer_state.yaw_micro_rad,
                                pitch_micro_rad: packet.observer_state.pitch_micro_rad,
                                crouching: packet.observer_state.crouching,
                                grounded: packet.observer_state.grounded,
                            },
                        };
                        let _ = p2_pred.reconcile_server_snapshot(&auth_snap)?;
                        p2_view.apply_delta_packet(&packet);
                    }
                    _ => {}
                }
            }
        }

        // Verify deterministic replay parity bit-for-bit.
        let replay_stream = server.export_replay_stream(genesis_snapshot);
        let replay_report = replay_stream.replay_and_verify()?;

        let lag_comp_rewind_ms = server.combat_hits().first().map_or(0, |h| h.rewind_ms);
        if lag_comp_rewind_ms > MAX_HITBOX_REWIND_MS {
            return Err(NetContractError::RewindWindowExceeded {
                requested_ms: lag_comp_rewind_ms,
                max_ms: MAX_HITBOX_REWIND_MS,
            });
        }
        let patch_activated_tick_server = server
            .activated_patches()
            .iter()
            .find(|&&(_, id)| id == patch_tx_id)
            .map_or(Tick::GENESIS, |&(t, _)| t);

        Ok(LoopbackUdpRangeReport {
            server_addr: server_addr.to_string(),
            ticks_simulated: total_ticks,
            rtt_ms: profile.base_rtt_ms,
            packet_loss_permille: profile.packet_loss_permille,
            udp_datagrams_sent: tx_pkts,
            udp_datagrams_received: rx_pkts,
            udp_bytes_transferred: tx_bytes.saturating_add(rx_bytes),
            corrupt_packet_rejected: server_checksum_rejects == 1 && client_checksum_rejects == 0,
            wire_wallhack_leaks,
            ram_wallhack_leaks,
            enemy_revealed_after_open,
            client_rollbacks: p1_pred.total_rollbacks() + p2_pred.total_rollbacks(),
            client_replayed_ticks: p1_pred.total_replayed_ticks() + p2_pred.total_replayed_ticks(),
            lag_comp_hits_confirmed: p1_hit_verdicts,
            lag_comp_rewind_ms,
            mid_join_chunks,
            mid_join_snapshot_bytes,
            mid_join_elapsed_ms,
            camel_injection_blocked,
            patch_tx_id,
            patch_activated_tick_server,
            patch_activated_tick_clients: vec![
                p1_activated_tick.unwrap_or(Tick::GENESIS),
                p2_activated_tick.unwrap_or(Tick::GENESIS),
            ],
            replay_bit_exact: replay_report.bit_exact_match,
            final_sim_blake3: server.sim_world_blake3(),
            final_physics_blake3: server.physics_blake3(),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_udp::run_live_udp_coop_range_verification;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MAX_HITBOX_REWIND_MS;

    #[test]
    fn nmn2_wire_codec_roundtrips_and_rejects_corruption_and_oversize() {
        let msg = WireMessage::JoinRequest {
            client_id: 7,
            team_id: 1,
            channel: TransportChannelKind::Udp,
        };
        let encoded = encode_wire_message(&msg).expect("encode JoinRequest");
        assert!(encoded.len() <= MAX_UDP_PACKET_BYTES);
        assert_eq!(&encoded[..4], b"NMN2");
        assert_eq!(decode_wire_message(&encoded).expect("decode"), msg);

        // Flip 1 bit -> BLAKE3 tag MUST reject.
        let mut bad = encoded.clone();
        *bad.last_mut().unwrap() ^= 0x01;
        assert!(decode_wire_message(&bad).is_err());

        // Oversized chunk -> rejected against MTU bound.
        let huge = WireMessage::JoinSnapshotChunk {
            snapshot_id: 1,
            chunk_index: 0,
            total_chunks: 1,
            snapshot_blake3: [0u8; 32],
            bytes: vec![0xAA; MAX_UDP_PACKET_BYTES],
        };
        assert!(encode_wire_message(&huge).is_err());

        // Truncated packet rejected.
        assert!(decode_wire_message(&encoded[..8]).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn live_os_loopback_udp_coop_range_verifies_all_invariants() {
        let r = run_live_udp_coop_range_verification().expect("live UDP loopback co-op range");
        assert!(r.corrupt_packet_rejected, "corrupt UDP packet must be rejected");
        assert_eq!(r.wire_wallhack_leaks, 0, "occluded enemy bytes leaked on UDP wire!");
        assert_eq!(r.ram_wallhack_leaks, 0, "occluded enemy leaked into client RAM!");
        assert!(r.enemy_revealed_after_open, "enemy should reveal after gate opens at T+30");
        assert!(r.client_rollbacks > 0 && r.client_replayed_ticks > 0);
        assert_eq!(r.lag_comp_hits_confirmed, 1);
        assert!(r.lag_comp_rewind_ms > 0 && r.lag_comp_rewind_ms <= MAX_HITBOX_REWIND_MS);
        assert!(r.mid_join_chunks >= 1 && r.mid_join_snapshot_bytes > 0);
        assert!(r.mid_join_elapsed_ms < 500);
        assert!(r.camel_injection_blocked);
        assert_eq!(r.patch_activated_tick_server, Tick(120));
        assert_eq!(r.patch_activated_tick_clients, vec![Tick(120), Tick(120)]);
        assert!(r.replay_bit_exact);
        assert!(r.udp_datagrams_sent > 200 && r.udp_datagrams_received > 200);
    }
}
