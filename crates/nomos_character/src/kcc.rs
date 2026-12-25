//! Real `oxijolt` (`CharacterVirtual`) Kinematic Character Controller (KCC).
//!
//! Enforces Nomos v2.0 architectural invariants:
//! - Single-threaded, cross-platform deterministic, double-precision `oxijolt::PhysicsWorld`.
//! - Region-relative `RVec3(f64)` feeding anchored to [`CellId`] with lossless conversion back
//!   to [`WorldPos`] (`I64Vec3` μm) via [`WorldPos::from_region_relative_meters_f64`].
//! - Bit-exact rollback via [`oxijolt::CharacterState`] and canonical BLAKE3 state digests.

use std::collections::BTreeMap;

use glam::{DVec3, I64Vec3};
use nomos_core::{math::DetMath, CellId, Tick, WorldPos};
use nomos_physics::BodyId;
use oxijolt::{
    BodySettings, CharacterId as JoltCharacterId, CharacterSettings, CharacterState,
    ExtendedUpdateSettings, GroundState as JoltGroundState, PhysicsWorld as OxijoltWorld,
    Quat as JoltQuat, QueryFilter, RVec3, Shape, Vec3 as JoltVec3, WorldSettings,
};

use crate::{CharacterError, KccConfig, KccGroundState};

/// Default Earth gravity along `-Y` (`-9.81 m/s²`) in right-handed `+Y` Up space.
pub const DEFAULT_GRAVITY_MPS2: [f32; 3] = [0.0, -9.81, 0.0];

/// Maximum walkable slope allowed by Jolt (`π/2` rad in microradians).
const MAX_JOLT_SLOPE_MICRO_RAD: i32 = 1_570_796;

/// Cosine of Jolt's default 75° forward stair-contact angle computed deterministically.
const WALK_STAIRS_COS_75_DEG_RAD: f32 = 75.0 * core::f32::consts::PI / 180.0;

/// Deterministic handle identifying a KCC inside [`JoltKccWorld`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KccHandle(pub u32);

/// Snapshot returned after stepping or querying a KCC.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KccStepOutput {
    pub tick: Tick,
    pub position: WorldPos,
    pub region_pos_m: DVec3,
    pub linear_velocity_mps: [f32; 3],
    pub ground_state: KccGroundState,
    pub ground_normal: [f32; 3],
}

/// Bit-exact rollback snapshot of a [`CharacterVirtualController`] / KCC handle.
#[derive(Clone, Debug, PartialEq)]
pub struct KccRollbackState {
    pub tick: Tick,
    pub position: WorldPos,
    pub linear_velocity_mps: [f32; 3],
    pub ground_state: KccGroundState,
    jolt_state: CharacterState,
}

impl KccRollbackState {
    /// Borrows the underlying `oxijolt::CharacterState` stream.
    #[inline]
    pub fn jolt_state(&self) -> &CharacterState {
        &self.jolt_state
    }

    /// Returns the raw `oxijolt::CharacterState` bytes for deterministic digesting.
    #[inline]
    pub fn jolt_state_bytes(&self) -> Vec<u8> {
        self.jolt_state.to_bytes()
    }
}

impl From<JoltGroundState> for KccGroundState {
    #[inline]
    fn from(state: JoltGroundState) -> Self {
        match state {
            JoltGroundState::OnGround => Self::Grounded,
            JoltGroundState::OnSteepGround => Self::SlidingSteepSlope,
            JoltGroundState::NotSupported | JoltGroundState::InAir => Self::Airborne,
        }
    }
}

impl KccGroundState {
    #[inline]
    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::Grounded => 0,
            Self::SlidingSteepSlope => 1,
            Self::Airborne => 2,
        }
    }
}

struct KccEntry {
    jolt_id: JoltCharacterId,
    config: KccConfig,
    ground_state: KccGroundState,
    vertical_velocity_mps: f32,
}

/// Deterministic, single-threaded `oxijolt` physics world hosting kinematic character controllers
/// and static test/environment colliders anchored at `anchor_cell`.
pub struct JoltKccWorld {
    tick: Tick,
    anchor_cell: CellId,
    gravity_mps2: [f32; 3],
    world: OxijoltWorld,
    static_bodies: BTreeMap<BodyId, oxijolt::BodyId>,
    characters: BTreeMap<KccHandle, KccEntry>,
}

impl core::fmt::Debug for JoltKccWorld {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JoltKccWorld")
            .field("tick", &self.tick)
            .field("anchor_cell", &self.anchor_cell)
            .field("static_body_count", &self.static_bodies.len())
            .field("character_count", &self.characters.len())
            .finish()
    }
}

impl JoltKccWorld {
    /// Creates a new deterministic single-threaded KCC world anchored at `anchor_cell`
    /// with default Earth gravity (`-9.81 m/s²` along `-Y`).
    pub fn new(anchor_cell: CellId) -> Result<Self, CharacterError> {
        Self::with_gravity(anchor_cell, DEFAULT_GRAVITY_MPS2)
    }

    /// Creates a new deterministic single-threaded KCC world with explicit gravity vector.
    pub fn with_gravity(
        anchor_cell: CellId,
        gravity_mps2: [f32; 3],
    ) -> Result<Self, CharacterError> {
        if !gravity_mps2.iter().all(|v| v.is_finite()) {
            return Err(CharacterError::InvalidInput("gravity must be finite"));
        }
        let settings = WorldSettings::default().single_threaded().gravity(
            JoltVec3::new(gravity_mps2[0], gravity_mps2[1], gravity_mps2[2]),
        );
        let world =
            OxijoltWorld::new(settings).map_err(|e| CharacterError::Jolt(e.to_string()))?;
        Ok(Self {
            tick: Tick::GENESIS,
            anchor_cell,
            gravity_mps2,
            world,
            static_bodies: BTreeMap::new(),
            characters: BTreeMap::new(),
        })
    }

    /// Current deterministic [`Tick`].
    #[inline]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Spatial region origin cell used for `i128` -> `RVec3(f64)` translation.
    #[inline]
    pub const fn anchor_cell(&self) -> CellId {
        self.anchor_cell
    }

    /// Configured world gravity vector in `m/s²`.
    #[inline]
    pub const fn gravity_mps2(&self) -> [f32; 3] {
        self.gravity_mps2
    }

    /// Converts an authoritative [`WorldPos`] into region-relative double-precision `RVec3`.
    #[inline]
    pub fn to_rvec3(&self, pos: WorldPos) -> RVec3 {
        let local = pos.region_relative_meters_f64(self.anchor_cell.origin_world_pos());
        RVec3::new(local.x, local.y, local.z)
    }

    /// Converts a region-relative double-precision `RVec3` back into an authoritative [`WorldPos`].
    #[inline]
    pub fn from_rvec3(&self, pos: RVec3) -> Result<(WorldPos, DVec3), CharacterError> {
        let region_pos_m = DVec3::new(
            DetMath::canonicalize_f64(pos.x),
            DetMath::canonicalize_f64(pos.y),
            DetMath::canonicalize_f64(pos.z),
        );
        let world_pos = WorldPos::from_region_relative_meters_f64(
            self.anchor_cell.origin_world_pos(),
            region_pos_m,
        )
        .ok_or(CharacterError::CoordinateOutOfRange)?;
        Ok((world_pos, region_pos_m))
    }

    /// Adds an axis-aligned static box collider defined in authoritative micrometer units.
    pub fn add_static_box_collider(
        &mut self,
        center: WorldPos,
        half_extents_um: I64Vec3,
    ) -> Result<BodyId, CharacterError> {
        self.add_oriented_static_box_collider(center, half_extents_um, 0, 0, 0)
    }

    /// Adds an oriented static box collider (floors, stairs, sloped ramps, walls) using
    /// deterministic software `libm` trigonometry (`R_y(yaw) * R_x(pitch) * R_z(roll)`).
    pub fn add_oriented_static_box_collider(
        &mut self,
        center: WorldPos,
        half_extents_um: I64Vec3,
        yaw_micro_rad: i32,
        pitch_micro_rad: i32,
        roll_micro_rad: i32,
    ) -> Result<BodyId, CharacterError> {
        if half_extents_um.x <= 0 || half_extents_um.y <= 0 || half_extents_um.z <= 0 {
            return Err(CharacterError::InvalidInput(
                "static box half extents must be strictly positive",
            ));
        }
        let shape = Shape::new_box(JoltVec3::new(
            (half_extents_um.x as f64 / 1_000_000.0) as f32,
            (half_extents_um.y as f64 / 1_000_000.0) as f32,
            (half_extents_um.z as f64 / 1_000_000.0) as f32,
        ))
        .map_err(|e| CharacterError::Jolt(e.to_string()))?;

        let rotation = euler_yxz_to_jolt_quat(yaw_micro_rad, pitch_micro_rad, roll_micro_rad);
        let settings = BodySettings::new_static()
            .position(self.to_rvec3(center))
            .rotation(rotation);
        let jolt_id = self
            .world
            .create_body(&shape, &settings)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;
        let body_id = BodyId(jolt_id.to_raw());
        self.static_bodies.insert(body_id, jolt_id);
        Ok(body_id)
    }

    /// Rebuilds Jolt's broad-phase acceleration structure deterministically after batch setup.
    pub fn optimize_broad_phase(&mut self) {
        self.world.optimize_broad_phase();
    }

    /// Creates a humanoid `CharacterVirtual` capsule KCC anchored at `spawn_pos` (foot position).
    pub fn create_humanoid_kcc(
        &mut self,
        config: KccConfig,
        spawn_pos: WorldPos,
    ) -> Result<KccHandle, CharacterError> {
        validate_kcc_config(config)?;
        let half_cyl_m = (config.capsule_half_height_um as f64 / 1_000_000.0) as f32;
        let radius_m = (config.capsule_radius_um as f64 / 1_000_000.0) as f32;
        let max_slope_rad = (config.max_walkable_slope_micro_rad as f32) * 1e-6_f32;

        let capsule = Shape::new_capsule(half_cyl_m, radius_m)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;
        let foot_offset = JoltVec3::new(0.0, half_cyl_m + radius_m, 0.0);
        let settings = CharacterSettings::new(&capsule)
            .shape_offset(foot_offset)
            .max_slope_angle(max_slope_rad);

        let jolt_id = self
            .world
            .create_character(&settings, self.to_rvec3(spawn_pos), JoltQuat::IDENTITY)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;
        self.world
            .refresh_character_contacts(jolt_id, &QueryFilter::new())
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;

        let ground_state = self
            .world
            .character(jolt_id)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?
            .ground_state()
            .into();
        let handle = KccHandle(jolt_id.to_raw());
        self.characters.insert(
            handle,
            KccEntry {
                jolt_id,
                config,
                ground_state,
                vertical_velocity_mps: 0.0,
            },
        );
        Ok(handle)
    }

    /// Refreshes contacts for `handle` without moving it (useful right after adding floor colliders).
    pub fn refresh_contacts(&mut self, handle: KccHandle) -> Result<KccGroundState, CharacterError> {
        let jolt_id = self
            .characters
            .get(&handle)
            .ok_or(CharacterError::UnknownHandle(handle))?
            .jolt_id;
        self.world
            .refresh_character_contacts(jolt_id, &QueryFilter::new())
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;
        let state: KccGroundState = self
            .world
            .character(jolt_id)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?
            .ground_state()
            .into();
        if let Some(entry) = self.characters.get_mut(&handle) {
            entry.ground_state = state;
        }
        Ok(state)
    }

    /// Advances the specified `CharacterVirtual` by `dt_s` seconds with gravity, step-up
    /// (`max_step_up_um`), and max slope (`max_walkable_slope_micro_rad`) constraints.
    pub fn step_kcc(
        &mut self,
        handle: KccHandle,
        desired_velocity_mps: [f32; 3],
        dt_s: f32,
    ) -> Result<KccStepOutput, CharacterError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(CharacterError::InvalidInput("dt_s must be finite and > 0"));
        }
        if !desired_velocity_mps.iter().all(|v| v.is_finite()) {
            return Err(CharacterError::InvalidInput(
                "desired_velocity_mps must be finite",
            ));
        }

        let (jolt_id, config, prev_vertical_vel) = {
            let entry = self
                .characters
                .get(&handle)
                .ok_or(CharacterError::UnknownHandle(handle))?;
            (entry.jolt_id, entry.config, entry.vertical_velocity_mps)
        };

        let (prev_ground, prev_ground_normal, prev_ground_vel) = {
            let ch = self
                .world
                .character(jolt_id)
                .map_err(|e| CharacterError::Jolt(e.to_string()))?;
            (
                KccGroundState::from(ch.ground_state()),
                ch.ground_normal(),
                ch.ground_velocity(),
            )
        };

        let mut vx = desired_velocity_mps[0];
        let mut vz = desired_velocity_mps[2];
        let vy = match prev_ground {
            KccGroundState::Grounded => {
                vx += prev_ground_vel.x;
                vz += prev_ground_vel.z;
                if desired_velocity_mps[1] > 0.0 {
                    // Explicit upward jump impulse while grounded.
                    desired_velocity_mps[1]
                } else {
                    // Maintain deterministic floor contact and enable Jolt stick-to-floor / stairs.
                    prev_ground_vel.y + self.gravity_mps2[1] * dt_s
                }
            }
            KccGroundState::SlidingSteepSlope => {
                // Project out any uphill horizontal component pushing into the steep slope so the
                // character cannot ascend slopes steeper than `max_walkable_slope_micro_rad`.
                let nx = prev_ground_normal.x;
                let nz = prev_ground_normal.z;
                let horiz_len_sq = nx * nx + nz * nz;
                if horiz_len_sq > 1e-8_f32 {
                    let dot_into = vx * nx + vz * nz;
                    if dot_into < 0.0 {
                        let scale = dot_into / horiz_len_sq;
                        vx -= scale * nx;
                        vz -= scale * nz;
                    }
                }
                // Apply downward gravity so the character slides cleanly down the steep slope.
                prev_vertical_vel + self.gravity_mps2[1] * dt_s
            }
            KccGroundState::Airborne => prev_vertical_vel + self.gravity_mps2[1] * dt_s,
        };

        let applied_vel = JoltVec3::new(
            DetMath::canonicalize_f32(vx),
            DetMath::canonicalize_f32(vy),
            DetMath::canonicalize_f32(vz),
        );
        self.world
            .character_mut(jolt_id)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?
            .set_linear_velocity(applied_vel)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;

        let step_up_m = (config.max_step_up_um as f64 / 1_000_000.0) as f32;
        let stick_down_m = if step_up_m > 0.25 { step_up_m } else { 0.25 };
        let cos_forward = DetMath::cos_f32(WALK_STAIRS_COS_75_DEG_RAD);
        let extended = ExtendedUpdateSettings::default()
            .walk_stairs_step_up(JoltVec3::new(0.0, step_up_m, 0.0))
            .stick_to_floor_step_down(JoltVec3::new(0.0, -stick_down_m, 0.0))
            .walk_stairs_cos_angle_forward_contact(cos_forward);

        let gravity = JoltVec3::new(
            self.gravity_mps2[0],
            self.gravity_mps2[1],
            self.gravity_mps2[2],
        );
        self.world
            .update_character(jolt_id, dt_s, gravity, &extended, &QueryFilter::new())
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;

        self.tick = self
            .tick
            .next()
            .ok_or(CharacterError::InvalidInput("tick counter overflow"))?;

        let snapshot = self.read_character_snapshot(jolt_id)?;
        if let Some(entry) = self.characters.get_mut(&handle) {
            entry.ground_state = snapshot.ground_state;
            entry.vertical_velocity_mps = match snapshot.ground_state {
                KccGroundState::Grounded => 0.0,
                KccGroundState::SlidingSteepSlope | KccGroundState::Airborne => {
                    snapshot.linear_velocity_mps[1]
                }
            };
        }
        Ok(snapshot)
    }

    /// Reads the current canonicalized pose, velocity, and ground state of `handle`.
    pub fn snapshot(&self, handle: KccHandle) -> Result<KccStepOutput, CharacterError> {
        let jolt_id = self
            .characters
            .get(&handle)
            .ok_or(CharacterError::UnknownHandle(handle))?
            .jolt_id;
        self.read_character_snapshot(jolt_id)
    }

    /// Saves a bit-exact rollback snapshot backed by [`oxijolt::CharacterState`].
    pub fn save_state(&self, handle: KccHandle) -> Result<KccRollbackState, CharacterError> {
        let entry = self
            .characters
            .get(&handle)
            .ok_or(CharacterError::UnknownHandle(handle))?;
        let ch = self
            .world
            .character(entry.jolt_id)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;
        let jolt_state = ch.save_state();
        let snap = self.read_character_snapshot(entry.jolt_id)?;
        Ok(KccRollbackState {
            tick: self.tick,
            position: snap.position,
            linear_velocity_mps: [
                snap.linear_velocity_mps[0],
                DetMath::canonicalize_f32(entry.vertical_velocity_mps),
                snap.linear_velocity_mps[2],
            ],
            ground_state: snap.ground_state,
            jolt_state,
        })
    }

    /// Restores a previously saved [`KccRollbackState`] for bit-exact continuation.
    pub fn restore_state(
        &mut self,
        handle: KccHandle,
        state: &KccRollbackState,
    ) -> Result<(), CharacterError> {
        let jolt_id = self
            .characters
            .get(&handle)
            .ok_or(CharacterError::UnknownHandle(handle))?
            .jolt_id;
        self.world
            .character_mut(jolt_id)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?
            .restore_state(&state.jolt_state)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;
        self.tick = state.tick;
        if let Some(entry) = self.characters.get_mut(&handle) {
            entry.ground_state = state.ground_state;
            entry.vertical_velocity_mps = state.linear_velocity_mps[1];
        }
        Ok(())
    }

    /// Computes a deterministic 32-byte BLAKE3 digest over the KCC's authoritative state and
    /// serialized `oxijolt::CharacterState` bytes.
    pub fn state_digest(&self, handle: KccHandle) -> Result<[u8; 32], CharacterError> {
        let entry = self
            .characters
            .get(&handle)
            .ok_or(CharacterError::UnknownHandle(handle))?;
        let ch = self
            .world
            .character(entry.jolt_id)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;
        let snap = self.read_character_snapshot(entry.jolt_id)?;
        let jolt_bytes = ch.save_state().to_bytes();

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_KCC_V2");
        hasher.update(&self.tick.0.to_le_bytes());
        hasher.update(&self.anchor_cell.0.x.to_le_bytes());
        hasher.update(&self.anchor_cell.0.y.to_le_bytes());
        hasher.update(&self.anchor_cell.0.z.to_le_bytes());
        hasher.update(&handle.0.to_le_bytes());
        hasher.update(&[snap.ground_state.tag()]);
        hasher.update(&snap.position.0.x.to_le_bytes());
        hasher.update(&snap.position.0.y.to_le_bytes());
        hasher.update(&snap.position.0.z.to_le_bytes());
        hasher.update(&snap.region_pos_m.x.to_le_bytes());
        hasher.update(&snap.region_pos_m.y.to_le_bytes());
        hasher.update(&snap.region_pos_m.z.to_le_bytes());
        for v in snap.linear_velocity_mps {
            hasher.update(&v.to_le_bytes());
        }
        for n in snap.ground_normal {
            hasher.update(&n.to_le_bytes());
        }
        hasher.update(&(jolt_bytes.len() as u64).to_le_bytes());
        hasher.update(&jolt_bytes);
        Ok(*hasher.finalize().as_bytes())
    }

    fn read_character_snapshot(
        &self,
        jolt_id: JoltCharacterId,
    ) -> Result<KccStepOutput, CharacterError> {
        let ch = self
            .world
            .character(jolt_id)
            .map_err(|e| CharacterError::Jolt(e.to_string()))?;
        let (position, region_pos_m) = self.from_rvec3(ch.position())?;
        let vel = ch.linear_velocity();
        let normal = ch.ground_normal();
        Ok(KccStepOutput {
            tick: self.tick,
            position,
            region_pos_m,
            linear_velocity_mps: [
                DetMath::canonicalize_f32(vel.x),
                DetMath::canonicalize_f32(vel.y),
                DetMath::canonicalize_f32(vel.z),
            ],
            ground_state: ch.ground_state().into(),
            ground_normal: [
                DetMath::canonicalize_f32(normal.x),
                DetMath::canonicalize_f32(normal.y),
                DetMath::canonicalize_f32(normal.z),
            ],
        })
    }
}

/// Ergonomic single-humanoid Kinematic Character Controller owning a deterministic
/// [`JoltKccWorld`] and a primary `oxijolt::CharacterVirtual`.
#[derive(Debug)]
pub struct CharacterVirtualController {
    world: JoltKccWorld,
    handle: KccHandle,
    config: KccConfig,
}

impl CharacterVirtualController {
    /// Creates a deterministic humanoid KCC controller at `spawn_pos` anchored to `anchor_cell`.
    pub fn create_humanoid_kcc(
        config: KccConfig,
        spawn_pos: WorldPos,
        anchor_cell: CellId,
    ) -> Result<Self, CharacterError> {
        let mut world = JoltKccWorld::new(anchor_cell)?;
        let handle = world.create_humanoid_kcc(config, spawn_pos)?;
        Ok(Self {
            world,
            handle,
            config,
        })
    }

    /// Adds an axis-aligned static box collider (floors, stairs, walls) to the KCC world.
    pub fn add_static_box_collider(
        &mut self,
        center: WorldPos,
        half_extents_um: I64Vec3,
    ) -> Result<BodyId, CharacterError> {
        self.world.add_static_box_collider(center, half_extents_um)
    }

    /// Adds an oriented static box collider (e.g., ramps / steep slopes) to the KCC world.
    pub fn add_oriented_static_box_collider(
        &mut self,
        center: WorldPos,
        half_extents_um: I64Vec3,
        yaw_micro_rad: i32,
        pitch_micro_rad: i32,
        roll_micro_rad: i32,
    ) -> Result<BodyId, CharacterError> {
        self.world.add_oriented_static_box_collider(
            center,
            half_extents_um,
            yaw_micro_rad,
            pitch_micro_rad,
            roll_micro_rad,
        )
    }

    /// Optimizes Jolt's broad-phase trees deterministically after adding static colliders.
    pub fn optimize_broad_phase(&mut self) {
        self.world.optimize_broad_phase();
    }

    /// Refreshes contacts at the current character pose without advancing simulation time.
    pub fn refresh_contacts(&mut self) -> Result<KccGroundState, CharacterError> {
        self.world.refresh_contacts(self.handle)
    }

    /// Steps the humanoid KCC by `dt_s` seconds with desired velocity (m/s), gravity,
    /// step-up climbing, and steep-slope sliding.
    pub fn step_kcc(
        &mut self,
        desired_velocity_mps: [f32; 3],
        dt_s: f32,
    ) -> Result<KccStepOutput, CharacterError> {
        self.world.step_kcc(self.handle, desired_velocity_mps, dt_s)
    }

    /// Returns the latest canonicalized pose, velocity, and ground snapshot.
    pub fn snapshot(&self) -> Result<KccStepOutput, CharacterError> {
        self.world.snapshot(self.handle)
    }

    /// Authoritative [`WorldPos`] (foot origin in integer micrometers).
    pub fn position(&self) -> Result<WorldPos, CharacterError> {
        Ok(self.world.snapshot(self.handle)?.position)
    }

    /// Current authoritative [`KccGroundState`].
    pub fn ground_state(&self) -> Result<KccGroundState, CharacterError> {
        Ok(self.world.snapshot(self.handle)?.ground_state)
    }

    /// Current deterministic [`Tick`].
    #[inline]
    pub const fn tick(&self) -> Tick {
        self.world.tick()
    }

    /// Configured KCC capsule and traversal parameters.
    #[inline]
    pub const fn config(&self) -> KccConfig {
        self.config
    }

    /// Anchor [`CellId`] of the underlying KCC world.
    #[inline]
    pub const fn anchor_cell(&self) -> CellId {
        self.world.anchor_cell()
    }

    /// Saves a bit-exact rollback snapshot backed by [`oxijolt::CharacterState`].
    pub fn save_state(&self) -> Result<KccRollbackState, CharacterError> {
        self.world.save_state(self.handle)
    }

    /// Restores a previously saved rollback snapshot.
    pub fn restore_state(&mut self, state: &KccRollbackState) -> Result<(), CharacterError> {
        self.world.restore_state(self.handle, state)
    }

    /// Deterministic BLAKE3 digest of the controller and `oxijolt::CharacterState`.
    pub fn state_digest(&self) -> Result<[u8; 32], CharacterError> {
        self.world.state_digest(self.handle)
    }

    /// Read-only access to the underlying [`JoltKccWorld`].
    #[inline]
    pub const fn world(&self) -> &JoltKccWorld {
        &self.world
    }

    /// Mutable access to the underlying [`JoltKccWorld`].
    #[inline]
    pub fn world_mut(&mut self) -> &mut JoltKccWorld {
        &mut self.world
    }
}

fn validate_kcc_config(config: KccConfig) -> Result<(), CharacterError> {
    if config.capsule_radius_um <= 0 {
        return Err(CharacterError::InvalidConfig(
            "capsule_radius_um must be > 0",
        ));
    }
    if config.capsule_half_height_um <= 0 {
        return Err(CharacterError::InvalidConfig(
            "capsule_half_height_um must be > 0",
        ));
    }
    if config.max_step_up_um < 0 {
        return Err(CharacterError::InvalidConfig("max_step_up_um must be >= 0"));
    }
    if !(0..=MAX_JOLT_SLOPE_MICRO_RAD).contains(&config.max_walkable_slope_micro_rad) {
        return Err(CharacterError::InvalidConfig(
            "max_walkable_slope_micro_rad must be in [0, 1_570_796]",
        ));
    }
    Ok(())
}

/// Deterministic `R_y(yaw) * R_x(pitch) * R_z(roll)` quaternion computed exclusively with `DetMath`.
fn euler_yxz_to_jolt_quat(yaw_micro_rad: i32, pitch_micro_rad: i32, roll_micro_rad: i32) -> JoltQuat {
    let (sy, cy) = DetMath::sin_cos_f32(((yaw_micro_rad as f32) * 1e-6_f32) * 0.5_f32);
    let (sp, cp) = DetMath::sin_cos_f32(((pitch_micro_rad as f32) * 1e-6_f32) * 0.5_f32);
    let (sr, cr) = DetMath::sin_cos_f32(((roll_micro_rad as f32) * 1e-6_f32) * 0.5_f32);

    let qy = glam::Quat::from_xyzw(0.0, sy, 0.0, cy);
    let qx = glam::Quat::from_xyzw(sp, 0.0, 0.0, cp);
    let qz = glam::Quat::from_xyzw(0.0, 0.0, sr, cr);
    let q = (qy * qx) * qz;

    let len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    let inv_len = if len_sq > 0.0 {
        1.0_f32 / DetMath::sqrt_f32(len_sq)
    } else {
        1.0_f32
    };
    JoltQuat::from_xyzw(
        DetMath::canonicalize_f32(q.x * inv_len),
        DetMath::canonicalize_f32(q.y * inv_len),
        DetMath::canonicalize_f32(q.z * inv_len),
        DetMath::canonicalize_f32(q.w * inv_len),
    )
}
