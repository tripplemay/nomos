//! Multi-Mission *《清河寨：1122》* Campaign Progression & Cross-Mission L2 Conservation.
//!
//! Unites three relational `.ron` stealth missions (`M01 -> M02 -> M03`) with zero raw quaternions:
//! - [`MissionId::M01QingheRelay`] (*《清河驿夜袭》*)
//! - [`MissionId::M02WatchtowerAmbush`] (*《望楼伏击》*)
//! - [`MissionId::M03GranaryExtraction`] (*《粮仓撤离》*)
//!
//! Enforces strict cross-mission L2 Modern Ammunition Conservation
//! (`carried_ammo_rounds + total_ammo_expended == expedition_ammo_cap`) so ammunition expended
//! in Mission 01 stays permanently depleted entering Missions 02 and 03.

use std::collections::BTreeMap;

use nomos_core::{Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_input::QuantizedInputFrame;
use nomos_world_ir::{
    normalize_yaw_micro_rad, ResolvedEntityRecord, ResolvedSceneLockfile, SceneVirtualDirectory,
    PI_MICRO_RAD,
};
use serde::{Deserialize, Serialize};

use crate::mission::{
    input_bits, AlertState, Mission01Session, MissionReplayOutcome, M01_INITIAL_MODERN_ROUNDS,
};
use crate::monte_carlo::{
    grade_scene_monte_carlo, MonteCarloConfig, MonteCarloDifficultyReport, MonteCarloRunSummary,
    MONTE_CARLO_RUNS,
};
use crate::verifier_4d::{
    verify_space_time_stealth, SpaceTimeVerificationReport, SpaceTimeVerifierConfig,
    DEFAULT_TICKS_PER_BUCKET,
};
use crate::vision::{
    build_m01_qinghe_sentries, extract_scene_occluders, JinSentrySpec, PatrolRoute, PatrolWaypoint,
};
use crate::{AmmoConservationError, SentryVisionInterlock};

/// Canonical mission roster for *《清河寨：1122》*.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MissionId {
    #[default]
    M01QingheRelay,
    M02WatchtowerAmbush,
    M03GranaryExtraction,
}

impl MissionId {
    /// Complete ordered campaign roster.
    pub const ALL: [Self; 3] = [
        Self::M01QingheRelay,
        Self::M02WatchtowerAmbush,
        Self::M03GranaryExtraction,
    ];

    /// Zero-based campaign index (`0..=2`).
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::M01QingheRelay => 0,
            Self::M02WatchtowerAmbush => 1,
            Self::M03GranaryExtraction => 2,
        }
    }

    /// One-based mission number (`1..=3`).
    #[inline]
    pub const fn number(self) -> u8 {
        match self {
            Self::M01QingheRelay => 1,
            Self::M02WatchtowerAmbush => 2,
            Self::M03GranaryExtraction => 3,
        }
    }

    /// Stable machine-readable scene/mission code.
    #[inline]
    pub const fn code(self) -> &'static str {
        match self {
            Self::M01QingheRelay => "m01_qinghe_relay",
            Self::M02WatchtowerAmbush => "m02_watchtower_ambush",
            Self::M03GranaryExtraction => "m03_granary_extraction",
        }
    }

    /// Crisp ASCII top-left HUD pill badge.
    #[inline]
    pub const fn hud_badge(self) -> &'static str {
        match self {
            Self::M01QingheRelay => "QINGHE 1122 M01",
            Self::M02WatchtowerAmbush => "QINGHE 1122 M02",
            Self::M03GranaryExtraction => "QINGHE 1122 M03",
        }
    }

    /// Human-readable mission title.
    #[inline]
    pub const fn title(self) -> &'static str {
        match self {
            Self::M01QingheRelay => "清河驿夜袭 (Qinghe Relay)",
            Self::M02WatchtowerAmbush => "望楼伏击 (Watchtower Ambush)",
            Self::M03GranaryExtraction => "粮仓撤离 (Granary Extraction)",
        }
    }

    /// Workspace-relative scene directory path.
    #[inline]
    pub const fn scene_rel_dir(self) -> &'static str {
        match self {
            Self::M01QingheRelay => "cartridges/tactical_stealth/scenes/m01_qinghe_relay",
            Self::M02WatchtowerAmbush => "cartridges/tactical_stealth/scenes/m02_watchtower_ambush",
            Self::M03GranaryExtraction => {
                "cartridges/tactical_stealth/scenes/m03_granary_extraction"
            }
        }
    }

    /// Parses `"1" | "2" | "3" | "m01" | "m02" | "m03"` or full mission codes.
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "1" | "m01" | "m01_qinghe_relay" | "qinghe_relay" => Ok(Self::M01QingheRelay),
            "2" | "m02" | "m02_watchtower_ambush" | "watchtower_ambush" => {
                Ok(Self::M02WatchtowerAmbush)
            }
            "3" | "m03" | "m03_granary_extraction" | "granary_extraction" => {
                Ok(Self::M03GranaryExtraction)
            }
            other => Err(format!(
                "unknown mission '{other}' (expected 1|2|3|m01|m02|m03)"
            )),
        }
    }

    /// Next mission wrapping `M03 -> M01` for free-play cycling (`]`).
    #[inline]
    pub const fn next(self) -> Self {
        match self {
            Self::M01QingheRelay => Self::M02WatchtowerAmbush,
            Self::M02WatchtowerAmbush => Self::M03GranaryExtraction,
            Self::M03GranaryExtraction => Self::M01QingheRelay,
        }
    }

    /// Previous mission wrapping `M01 -> M03` for free-play cycling (`[`).
    #[inline]
    pub const fn prev(self) -> Self {
        match self {
            Self::M01QingheRelay => Self::M03GranaryExtraction,
            Self::M02WatchtowerAmbush => Self::M01QingheRelay,
            Self::M03GranaryExtraction => Self::M02WatchtowerAmbush,
        }
    }

    /// Strictly linear next campaign mission (`None` after `M03`).
    #[inline]
    pub const fn campaign_next(self) -> Option<Self> {
        match self {
            Self::M01QingheRelay => Some(Self::M02WatchtowerAmbush),
            Self::M02WatchtowerAmbush => Some(Self::M03GranaryExtraction),
            Self::M03GranaryExtraction => None,
        }
    }
}

/// Resolves the embedded relational `.ron` scene lockfile for any campaign mission
/// deterministically on Native and `wasm32-unknown-unknown`.
pub fn load_mission_resolved_scene(mission: MissionId) -> ResolvedSceneLockfile {
    let mut prefab_files = BTreeMap::new();
    let mut layer_files = BTreeMap::new();

    let scene_ron = match mission {
        MissionId::M01QingheRelay => {
            prefab_files.insert(
                "qinghe_prefabs.ron".to_owned(),
                include_str!("../scenes/m01_qinghe_relay/prefabs/qinghe_prefabs.ron").to_owned(),
            );
            layer_files.insert(
                "01_architecture.ron".to_owned(),
                include_str!("../scenes/m01_qinghe_relay/layers/01_architecture.ron").to_owned(),
            );
            layer_files.insert(
                "02_actors_and_props.ron".to_owned(),
                include_str!("../scenes/m01_qinghe_relay/layers/02_actors_and_props.ron")
                    .to_owned(),
            );
            include_str!("../scenes/m01_qinghe_relay/scene.ron").to_owned()
        }
        MissionId::M02WatchtowerAmbush => {
            prefab_files.insert(
                "watchtower_prefabs.ron".to_owned(),
                include_str!("../scenes/m02_watchtower_ambush/prefabs/watchtower_prefabs.ron")
                    .to_owned(),
            );
            layer_files.insert(
                "01_architecture.ron".to_owned(),
                include_str!("../scenes/m02_watchtower_ambush/layers/01_architecture.ron")
                    .to_owned(),
            );
            layer_files.insert(
                "02_actors_and_props.ron".to_owned(),
                include_str!("../scenes/m02_watchtower_ambush/layers/02_actors_and_props.ron")
                    .to_owned(),
            );
            include_str!("../scenes/m02_watchtower_ambush/scene.ron").to_owned()
        }
        MissionId::M03GranaryExtraction => {
            prefab_files.insert(
                "granary_prefabs.ron".to_owned(),
                include_str!("../scenes/m03_granary_extraction/prefabs/granary_prefabs.ron")
                    .to_owned(),
            );
            layer_files.insert(
                "01_architecture.ron".to_owned(),
                include_str!("../scenes/m03_granary_extraction/layers/01_architecture.ron")
                    .to_owned(),
            );
            layer_files.insert(
                "02_actors_and_props.ron".to_owned(),
                include_str!("../scenes/m03_granary_extraction/layers/02_actors_and_props.ron")
                    .to_owned(),
            );
            include_str!("../scenes/m03_granary_extraction/scene.ron").to_owned()
        }
    };

    let vdir = SceneVirtualDirectory {
        scene_ron,
        prefab_files,
        layer_files,
    };
    vdir.resolve()
        .expect("embedded campaign mission scene must resolve deterministically")
}

/// Authoritative infiltration objective threshold position for `mission`.
#[inline]
pub fn mission_objective_pos(mission: MissionId) -> WorldPos {
    let z_m = match mission {
        MissionId::M01QingheRelay => -18,
        MissionId::M02WatchtowerAmbush => -18,
        MissionId::M03GranaryExtraction => -17,
    };
    WorldPos::from_meters_i64(0, 0, z_m).expect("valid mission objective pos")
}

/// Safe `nomos_nav` A* corridor goal clear of `0.35m` inflated doorway collider bounds.
#[inline]
pub fn mission_nav_goal_pos(mission: MissionId) -> WorldPos {
    let z_m = match mission {
        MissionId::M01QingheRelay => -17,
        MissionId::M02WatchtowerAmbush => -17,
        MissionId::M03GranaryExtraction => -16,
    };
    WorldPos::from_meters_i64(0, 0, z_m).expect("valid mission nav goal pos")
}

/// Canonical 4D Space-Time A* verifier bounds for `mission`.
pub const fn mission_verifier_config(mission: MissionId) -> SpaceTimeVerifierConfig {
    let obj_z = match mission {
        MissionId::M01QingheRelay => -18,
        MissionId::M02WatchtowerAmbush => -18,
        MissionId::M03GranaryExtraction => -17,
    };
    SpaceTimeVerifierConfig {
        min_x_m: -12,
        max_x_m: 12,
        min_z_m: -20,
        max_z_m: 2,
        elevation_um: 0,
        spawn_grid: (0, 0),
        objective_grid: (0, obj_z),
        ticks_per_bucket: DEFAULT_TICKS_PER_BUCKET,
        max_time_buckets: 160,
    }
}

/// Builds the synchronized 3-sentry tactical patrol roster for `mission`.
pub fn build_mission_sentries(
    mission: MissionId,
    lockfile: &ResolvedSceneLockfile,
) -> Vec<JinSentrySpec> {
    match mission {
        MissionId::M01QingheRelay => build_m01_qinghe_sentries(lockfile),
        MissionId::M02WatchtowerAmbush => build_m02_watchtower_sentries(lockfile),
        MissionId::M03GranaryExtraction => build_m03_granary_sentries(lockfile),
    }
}

fn build_m02_watchtower_sentries(lockfile: &ResolvedSceneLockfile) -> Vec<JinSentrySpec> {
    let by_id: BTreeMap<&str, &ResolvedEntityRecord> = lockfile
        .entities
        .iter()
        .map(|rec| (rec.id.as_str(), rec))
        .collect();

    let west_pos = by_id
        .get("archer_west")
        .map(|r| r.world_pos)
        .unwrap_or_else(|| WorldPos::from_micrometers(-8_000_000, 6_500_000, -10_000_000));
    let east_pos = by_id
        .get("archer_east")
        .map(|r| r.world_pos)
        .unwrap_or_else(|| WorldPos::from_micrometers(8_000_000, 6_500_000, -14_000_000));
    let bridge_pos = by_id
        .get("jin_bridge_patrol")
        .map(|r| r.world_pos)
        .unwrap_or_else(|| WorldPos::from_meters_i64(-4, 0, -15).expect("valid pos"));

    vec![
        JinSentrySpec {
            id: "archer_west".to_owned(),
            initial_pos: west_pos,
            initial_yaw_micro_rad: normalize_yaw_micro_rad(-2_300_000), // South-East (+X,+Z)
            vision: SentryVisionInterlock {
                sight_range_um: 14 * MICROMETERS_PER_METER,
                half_fov_micro_rad: 390_000, // ~22.3 deg
                alertness_permille: 0,
                floor_cutaway_layer: 1,
            },
            patrol: PatrolRoute {
                waypoints: vec![
                    PatrolWaypoint {
                        position: west_pos,
                        dwell_yaw_micro_rad: -2_300_000, // Covers southern approach
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                    PatrolWaypoint {
                        position: west_pos,
                        dwell_yaw_micro_rad: -1_720_000, // Swings East toward central yard (leaves north doorway open)
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                ],
            },
        },
        JinSentrySpec {
            id: "archer_east".to_owned(),
            initial_pos: east_pos,
            initial_yaw_micro_rad: normalize_yaw_micro_rad(2_350_000), // South-West (-X,+Z)
            vision: SentryVisionInterlock {
                sight_range_um: 14 * MICROMETERS_PER_METER,
                half_fov_micro_rad: 390_000,
                alertness_permille: 0,
                floor_cutaway_layer: 1,
            },
            patrol: PatrolRoute {
                waypoints: vec![
                    PatrolWaypoint {
                        position: east_pos,
                        dwell_yaw_micro_rad: 2_350_000, // Synchronized south-yard sweep
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                    PatrolWaypoint {
                        position: east_pos,
                        dwell_yaw_micro_rad: 1_800_000, // Swings West across central corridor
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                ],
            },
        },
        JinSentrySpec {
            id: "jin_bridge_patrol".to_owned(),
            initial_pos: bridge_pos,
            initial_yaw_micro_rad: PI_MICRO_RAD as i32,
            vision: SentryVisionInterlock {
                sight_range_um: 12 * MICROMETERS_PER_METER,
                half_fov_micro_rad: 500_000, // ~28.6 deg
                alertness_permille: 0,
                floor_cutaway_layer: 0,
            },
            patrol: PatrolRoute {
                waypoints: vec![
                    PatrolWaypoint {
                        position: bridge_pos,
                        dwell_yaw_micro_rad: PI_MICRO_RAD as i32, // South (+Z)
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                    PatrolWaypoint {
                        position: WorldPos::from_meters_i64(4, 0, -15).expect("valid pos"),
                        dwell_yaw_micro_rad: 2_356_194, // South-West
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                ],
            },
        },
    ]
}

fn build_m03_granary_sentries(lockfile: &ResolvedSceneLockfile) -> Vec<JinSentrySpec> {
    let by_id: BTreeMap<&str, &ResolvedEntityRecord> = lockfile
        .entities
        .iter()
        .map(|rec| (rec.id.as_str(), rec))
        .collect();

    let cap_pos = by_id
        .get("jin_granary_captain")
        .map(|r| r.world_pos)
        .unwrap_or_else(|| WorldPos::from_meters_i64(-2, 0, -15).expect("valid pos"));
    let east_pos = by_id
        .get("jin_east_warden")
        .map(|r| r.world_pos)
        .unwrap_or_else(|| WorldPos::from_micrometers(6_500_000, 0, -7_000_000));
    let west_pos = by_id
        .get("jin_west_warden")
        .map(|r| r.world_pos)
        .unwrap_or_else(|| WorldPos::from_meters_i64(-6, 0, -13).expect("valid pos"));

    vec![
        JinSentrySpec {
            id: "jin_granary_captain".to_owned(),
            initial_pos: cap_pos,
            initial_yaw_micro_rad: PI_MICRO_RAD as i32,
            vision: SentryVisionInterlock {
                sight_range_um: 12 * MICROMETERS_PER_METER,
                half_fov_micro_rad: 520_000,
                alertness_permille: 0,
                floor_cutaway_layer: 0,
            },
            patrol: PatrolRoute {
                waypoints: vec![
                    PatrolWaypoint {
                        position: cap_pos,
                        dwell_yaw_micro_rad: PI_MICRO_RAD as i32,
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                    PatrolWaypoint {
                        position: WorldPos::from_meters_i64(3, 0, -15).expect("valid pos"),
                        dwell_yaw_micro_rad: 2_356_194,
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                ],
            },
        },
        JinSentrySpec {
            id: "jin_east_warden".to_owned(),
            initial_pos: east_pos,
            initial_yaw_micro_rad: normalize_yaw_micro_rad(2_350_000), // South-West
            vision: SentryVisionInterlock {
                sight_range_um: 9 * MICROMETERS_PER_METER,
                half_fov_micro_rad: 410_000,
                alertness_permille: 0,
                floor_cutaway_layer: 0,
            },
            patrol: PatrolRoute {
                waypoints: vec![
                    PatrolWaypoint {
                        position: east_pos,
                        dwell_yaw_micro_rad: 2_350_000, // Sweeps south-east approach
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                    PatrolWaypoint {
                        position: WorldPos::from_micrometers(6_500_000, 0, -13_000_000),
                        dwell_yaw_micro_rad: 1_150_000, // Turns North-West opening south-east pillar lane
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                ],
            },
        },
        JinSentrySpec {
            id: "jin_west_warden".to_owned(),
            initial_pos: west_pos,
            initial_yaw_micro_rad: normalize_yaw_micro_rad(-2_250_000), // South-East
            vision: SentryVisionInterlock {
                sight_range_um: 9 * MICROMETERS_PER_METER,
                half_fov_micro_rad: 410_000,
                alertness_permille: 0,
                floor_cutaway_layer: 0,
            },
            patrol: PatrolRoute {
                waypoints: vec![
                    PatrolWaypoint {
                        position: west_pos,
                        dwell_yaw_micro_rad: -2_250_000, // Sweeps south-west yard
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                    PatrolWaypoint {
                        position: WorldPos::from_meters_i64(-6, 0, -7).expect("valid pos"),
                        dwell_yaw_micro_rad: -950_000, // Swings North-East opening west flank window
                        dwell_ticks: 40,
                        travel_ticks_to_next: 40,
                    },
                ],
            },
        },
    ]
}

/// Runs the offline 4D Space-Time A* stealth solvability & anti-cheese verifier for `mission`.
pub fn verify_mission_stealth(mission: MissionId) -> SpaceTimeVerificationReport {
    let lockfile = load_mission_resolved_scene(mission);
    let occluders = extract_scene_occluders(&lockfile);
    let sentries = build_mission_sentries(mission, &lockfile);
    verify_space_time_stealth(&sentries, &occluders, mission_verifier_config(mission))
}

/// Runs the deterministic 64x human-error Monte Carlo difficulty grader for `mission`.
pub fn grade_mission_monte_carlo(
    mission: MissionId,
    base_seed: u64,
) -> (MonteCarloDifficultyReport, Vec<MonteCarloRunSummary>) {
    let lockfile = load_mission_resolved_scene(mission);
    let sentries = build_mission_sentries(mission, &lockfile);
    let baseline = verify_mission_stealth(mission);
    let cfg = MonteCarloConfig {
        runs: MONTE_CARLO_RUNS,
        base_seed,
        ..MonteCarloConfig::m01_default(base_seed)
    };
    grade_scene_monte_carlo(&lockfile, &sentries, &baseline, cfg)
}

/// Generates a deterministic scripted stealth [`QuantizedInputFrame`] tape from the
/// 4D Space-Time A* optimal route of `mission`.
pub fn build_mission_scripted_infiltration_inputs(
    mission: MissionId,
    fire_suppressed_shot: bool,
) -> Vec<QuantizedInputFrame> {
    let report = verify_mission_stealth(mission);
    assert!(
        report.solvable && report.path_waypoints.len() >= 2,
        "mission {} must have a solvable 4D path",
        mission.code()
    );

    let tpb = DEFAULT_TICKS_PER_BUCKET;
    let mut frames = Vec::with_capacity(report.path_waypoints.len() * (tpb as usize) + 2);
    let mut tick_cursor = 0_u64;

    for pair in report.path_waypoints.windows(2) {
        let (ax, az, _) = pair[0];
        let (bx, bz, _) = pair[1];
        let move_x = ((bx - ax) * 1000) as i16;
        let move_z = ((bz - az) * 1000) as i16;

        for sub in 0..tpb {
            let mut mask = 0_u32;
            if tick_cursor == 0 && sub == 0 {
                mask |= input_bits::CROUCH_TOGGLE;
            }
            frames.push(QuantizedInputFrame {
                tick: Tick(tick_cursor),
                move_x_permille: move_x,
                move_z_permille: move_z,
                aim_yaw_delta_micro_rad: 0,
                aim_pitch_delta_micro_rad: 0,
                action_buttons_mask: mask,
            });
            tick_cursor += 1;
        }
    }

    if fire_suppressed_shot {
        frames.push(QuantizedInputFrame {
            tick: Tick(tick_cursor),
            move_x_permille: 0,
            move_z_permille: 0,
            aim_yaw_delta_micro_rad: 0,
            aim_pitch_delta_micro_rad: 0,
            action_buttons_mask: input_bits::FIRE_SUPPRESSED | input_bits::INTERACT_OBJECTIVE,
        });
    }

    frames
}

/// Runs a full deterministic replay of `mission` starting with `initial_rounds` conserved ammo.
pub fn run_mission_replay(
    mission: MissionId,
    initial_rounds: u32,
    inputs: &[QuantizedInputFrame],
) -> Result<MissionReplayOutcome, AmmoConservationError> {
    let lockfile = load_mission_resolved_scene(mission);
    let mut session = Mission01Session::for_mission(mission, &lockfile, initial_rounds);
    for &frame in inputs {
        session.step_frame(frame)?;
    }
    Ok(session.outcome())
}

/// Recorded completion entry for one mission inside [`CampaignState`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignMissionRecord {
    pub mission: MissionId,
    pub completed_tick: Tick,
    pub alert_state: AlertState,
    pub ammo_entered: u32,
    pub ammo_remaining: u32,
    pub ammo_expended: u32,
    pub sim_blake3: [u8; 32],
}

/// Connected `M01 -> M02 -> M03` campaign state enforcing cross-mission L2 Modern Ammunition
/// Conservation (`carried_ammo_rounds + total_ammo_expended == expedition_ammo_cap`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignState {
    pub current_mission: MissionId,
    pub expedition_ammo_cap: u32,
    pub carried_ammo_rounds: u32,
    pub total_ammo_expended: u32,
    pub completed_missions: Vec<CampaignMissionRecord>,
}

impl Default for CampaignState {
    fn default() -> Self {
        Self::new(M01_INITIAL_MODERN_ROUNDS)
    }
}

impl CampaignState {
    /// Initializes a fresh campaign starting at Mission 01 with `expedition_ammo_cap` rounds.
    pub const fn new(expedition_ammo_cap: u32) -> Self {
        Self {
            current_mission: MissionId::M01QingheRelay,
            expedition_ammo_cap,
            carried_ammo_rounds: expedition_ammo_cap,
            total_ammo_expended: 0,
            completed_missions: Vec::new(),
        }
    }

    /// Verifies the cross-mission L2 conservation invariant.
    pub const fn verify_conservation_invariant(&self) -> Result<(), AmmoConservationError> {
        match self.carried_ammo_rounds.checked_add(self.total_ammo_expended) {
            Some(sum) if sum == self.expedition_ammo_cap => Ok(()),
            _ => Err(AmmoConservationError::SupplyConservationBroken {
                current: self.carried_ammo_rounds,
                expended: self.total_ammo_expended,
                initial_cap: self.expedition_ammo_cap,
            }),
        }
    }

    /// Records completion of `mission`, rejects any ammo creation, and returns the next mission
    /// (`Some(M02)`, `Some(M03)`, or `None` when the full campaign is cleared).
    pub fn record_mission_completion(
        &mut self,
        mission: MissionId,
        outcome: &MissionReplayOutcome,
    ) -> Result<Option<MissionId>, AmmoConservationError> {
        self.verify_conservation_invariant()?;
        if outcome.remaining_ammo > self.carried_ammo_rounds {
            return Err(AmmoConservationError::UnauthorizedAmmoCreation {
                previous: self.carried_ammo_rounds,
                next: outcome.remaining_ammo,
            });
        }
        let spent = self.carried_ammo_rounds - outcome.remaining_ammo;
        self.carried_ammo_rounds = outcome.remaining_ammo;
        self.total_ammo_expended = self.total_ammo_expended.saturating_add(spent);
        self.verify_conservation_invariant()?;

        let rec = CampaignMissionRecord {
            mission,
            completed_tick: outcome.final_tick,
            alert_state: outcome.alert_state,
            ammo_entered: outcome.remaining_ammo + spent,
            ammo_remaining: outcome.remaining_ammo,
            ammo_expended: spent,
            sim_blake3: outcome.sim_blake3,
        };
        if let Some(existing) = self
            .completed_missions
            .iter_mut()
            .find(|r| r.mission == mission)
        {
            *existing = rec;
        } else {
            self.completed_missions.push(rec);
        }

        let next = mission.campaign_next();
        if let Some(next_mission) = next {
            self.current_mission = next_mission;
        }
        Ok(next)
    }

    /// Returns `true` once all three campaign missions have been completed.
    #[inline]
    pub fn is_campaign_complete(&self) -> bool {
        MissionId::ALL
            .iter()
            .all(|m| self.completed_missions.iter().any(|r| r.mission == *m))
    }
}

/// Runs the complete `M01 -> M02 -> M03` campaign deterministically end-to-end with ammo carry-over.
pub fn run_full_campaign_replay(
    fire_one_shot_per_mission: bool,
) -> Result<CampaignState, AmmoConservationError> {
    let mut campaign = CampaignState::new(M01_INITIAL_MODERN_ROUNDS);
    for mission in MissionId::ALL {
        let inputs = build_mission_scripted_infiltration_inputs(mission, fire_one_shot_per_mission);
        let outcome = run_mission_replay(mission, campaign.carried_ammo_rounds, &inputs)?;
        let _ = campaign.record_mission_completion(mission, &outcome)?;
    }
    Ok(campaign)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monte_carlo::M01_MONTE_CARLO_DEFAULT_SEED;
    use nomos_world_ir::resolve_scene_directory;
    use std::path::Path;

    #[test]
    fn all_three_campaign_scenes_match_disk_lockfiles_and_pass_4d_and_monte_carlo() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for mission in MissionId::ALL {
            let embedded = load_mission_resolved_scene(mission);
            let disk = resolve_scene_directory(&root.join(mission.scene_rel_dir()))
                .expect("resolve campaign scene from disk");
            assert_eq!(
                embedded.resolved_blake3,
                disk.resolved_blake3,
                "embedded vs disk lockfile mismatch for {}",
                mission.code()
            );

            let report = verify_mission_stealth(mission);
            assert!(
                report.solvable,
                "mission {} MUST be solvable under 4D Space-Time A*",
                mission.code()
            );
            assert!(
                !report.cheese_spawn_skip_detected,
                "mission {} MUST NOT allow straight-line rush cheese!",
                mission.code()
            );

            let seed = M01_MONTE_CARLO_DEFAULT_SEED ^ (u64::from(mission.number()) * 0x1122_3344);
            let (mc_a, runs_a) = grade_mission_monte_carlo(mission, seed);
            let (mc_b, _) = grade_mission_monte_carlo(mission, seed);
            assert_eq!(mc_a.report_blake3, mc_b.report_blake3);
            assert!(runs_a.iter().all(|r| r.ammo_conservation_valid));
            assert!(
                mc_a.clear_rate_permille >= 350,
                "mission {} clear rate {}‰ too low (expected >= 350‰, grade={:?})",
                mission.code(),
                mc_a.clear_rate_permille,
                mc_a.grade
            );
        }
    }

    #[test]
    fn full_campaign_progression_conserves_ammo_and_rejects_fabrication() {
        let campaign = run_full_campaign_replay(true).expect("run full M01->M02->M03 campaign");
        assert!(campaign.is_campaign_complete());
        assert_eq!(campaign.completed_missions.len(), 3);
        assert_eq!(campaign.expedition_ammo_cap, M01_INITIAL_MODERN_ROUNDS);
        assert_eq!(campaign.carried_ammo_rounds, M01_INITIAL_MODERN_ROUNDS - 3);
        assert_eq!(campaign.total_ammo_expended, 3);
        assert!(campaign.verify_conservation_invariant().is_ok());

        for (i, rec) in campaign.completed_missions.iter().enumerate() {
            let expected_entered = M01_INITIAL_MODERN_ROUNDS - (i as u32);
            assert_eq!(rec.ammo_entered, expected_entered);
            assert_eq!(rec.ammo_remaining, expected_entered - 1);
            assert_eq!(rec.ammo_expended, 1);
        }

        // Fabricated ammo increase across missions MUST be rejected!
        let mut cheat = CampaignState::new(30);
        cheat.carried_ammo_rounds = 25;
        cheat.total_ammo_expended = 5;
        let fake_outcome = MissionReplayOutcome {
            final_tick: Tick(100),
            objective_complete: true,
            alert_state: AlertState::Unaware,
            remaining_ammo: 29,
            sim_blake3: [0_u8; 32],
        };
        assert!(matches!(
            cheat.record_mission_completion(MissionId::M02WatchtowerAmbush, &fake_outcome),
            Err(AmmoConservationError::UnauthorizedAmmoCreation { .. })
        ));
    }
}
