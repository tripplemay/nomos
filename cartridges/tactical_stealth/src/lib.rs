#![forbid(unsafe_code)]
//! `cartridge_tactical_stealth` — Genre Cartridge #1: *《清河寨：1122》(Qinghe Stronghold: 1122)*.
//!
//! Pluggable Northern Song Dynasty real-time tactical stealth + stronghold armory cartridge.
//! Depends strictly one-way on `nomos_core`, `nomos_ecs`, and `nomos_world_ir` (every `nomos_*`
//! engine crate maintains **zero reverse dependency** on `cartridges/*`).
//!
//! Demonstrates:
//! 1. Cross-WASM `#[repr(C, align(8))]` [`PodComponent`] types (`ModernAmmoStock`, `SentryVisionInterlock`).
//! 2. **L2 Domain Conservation Contract**: Modern breach-loaded firearm ammunition brought into
//!    1122 AD obeys strict monotonic non-increasing depletion (`current + expended == initial_cap`).
//! 3. Quaternion-free `SceneIrDocument` construction & deterministic `SimWorld` -> `PresentationWorld` sync.
//! 4. Tactical [`vision`] Vision-Interlock Graph & zero-light-leak roof cutaway masks.
//! 5. Offline 4D Space-Time A* anti-cheese solvability verification ([`verifier_4d`]).
//! 6. L2 64x deterministic human-error Monte Carlo difficulty grading ([`monte_carlo`]).
//! 7. Playable Mission 01 `QuantizedInputFrame` replay simulation loop ([`mission`]).

pub mod assets;
pub mod campaign;
pub mod mission;
pub mod monte_carlo;
pub mod verifier_4d;
pub mod vision;

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use nomos_core::{Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_ecs::{EntityId, PodComponent, PresentationWorld, SimTransform, SimWorld};
use nomos_world_ir::{
    CardinalDirection, EntityIrNode, FacingTarget, IrValue, PlacementExpr, PrefabRef,
    SceneIrDocument, WorldIrError,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Cartridge human-readable identifier.
pub const CARTRIDGE_TITLE: &str = "清河寨：1122 (Qinghe Stronghold: 1122)";

/// POD component tracking modern non-renewable firearm ammunition in 1122 AD (`16` bytes, `align(8)`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ModernAmmoStock {
    /// Remaining chamber + magazine rounds.
    pub current_rounds: u32,
    /// Immutable initial expedition supply ceiling brought into 1122 AD.
    pub initial_supply_cap: u32,
    /// Cumulative rounds fired across all ticks.
    pub expended_rounds: u32,
    /// Explicit zero-padding to keep total struct size an exact multiple of `align(8)` (`16` bytes).
    pub _pad: u32,
}

impl PodComponent for ModernAmmoStock {
    const NAME: &'static str = "cartridge_tactical_stealth::ModernAmmoStock";
}

/// POD component representing a Jin-dynasty sentry's tactical vision cone (`16` bytes, `align(8)`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SentryVisionInterlock {
    /// Sight range in micrometers.
    pub sight_range_um: i64,
    /// Horizontal half-FOV in microradians.
    pub half_fov_micro_rad: i32,
    /// Alertness level in permille (`0..=1000`).
    pub alertness_permille: u16,
    /// Roof cutaway visibility group ID.
    pub floor_cutaway_layer: u16,
}

impl PodComponent for SentryVisionInterlock {
    const NAME: &'static str = "cartridge_tactical_stealth::SentryVisionInterlock";
}

/// L2 domain conservation violations for *《清河寨：1122》* modern ordnance rules.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AmmoConservationError {
    #[error("dry-fire underflow: requested {requested} rounds, only {available} remaining")]
    DryFireUnderflow { requested: u32, available: u32 },
    #[error("L2 conservation violation: current({current}) + expended({expended}) != initial_cap({initial_cap})")]
    SupplyConservationBroken {
        current: u32,
        expended: u32,
        initial_cap: u32,
    },
    #[error(
        "L2 monotonic depletion violation: rounds increased from {previous} to {next} in 1122 AD"
    )]
    UnauthorizedAmmoCreation { previous: u32, next: u32 },
    #[error("entity {0:?} has no ModernAmmoStock attached")]
    MissingAmmoComponent(EntityId),
}

impl ModernAmmoStock {
    /// Initializes a conserved modern ammunition supply pool.
    #[inline]
    pub const fn new_expedition_loadout(initial_rounds: u32) -> Self {
        Self {
            current_rounds: initial_rounds,
            initial_supply_cap: initial_rounds,
            expended_rounds: 0,
            _pad: 0,
        }
    }

    /// Verifies the L2 invariant `current_rounds + expended_rounds == initial_supply_cap`.
    pub const fn verify_conservation_invariant(&self) -> Result<(), AmmoConservationError> {
        match self.current_rounds.checked_add(self.expended_rounds) {
            Some(sum) if sum == self.initial_supply_cap => Ok(()),
            _ => Err(AmmoConservationError::SupplyConservationBroken {
                current: self.current_rounds,
                expended: self.expended_rounds,
                initial_cap: self.initial_supply_cap,
            }),
        }
    }

    /// Verifies a state transition `before -> after` obeys strict monotonic non-increasing rounds
    /// AND total expedition supply conservation.
    pub const fn verify_transition(
        before: &Self,
        after: &Self,
    ) -> Result<(), AmmoConservationError> {
        if let Err(e) = before.verify_conservation_invariant() {
            return Err(e);
        }
        if let Err(e) = after.verify_conservation_invariant() {
            return Err(e);
        }
        if after.initial_supply_cap != before.initial_supply_cap
            || after.current_rounds > before.current_rounds
        {
            return Err(AmmoConservationError::UnauthorizedAmmoCreation {
                previous: before.current_rounds,
                next: after.current_rounds,
            });
        }
        Ok(())
    }

    /// Consumes `rounds_to_fire` deterministically, enforcing L2 monotonic depletion & conservation.
    pub fn try_consume_rounds(&self, rounds_to_fire: u32) -> Result<Self, AmmoConservationError> {
        self.verify_conservation_invariant()?;
        if rounds_to_fire > self.current_rounds {
            return Err(AmmoConservationError::DryFireUnderflow {
                requested: rounds_to_fire,
                available: self.current_rounds,
            });
        }
        let next = Self {
            current_rounds: self.current_rounds - rounds_to_fire,
            initial_supply_cap: self.initial_supply_cap,
            expended_rounds: self.expended_rounds + rounds_to_fire,
            _pad: 0,
        };
        Self::verify_transition(self, &next)?;
        Ok(next)
    }
}

/// Fires `rounds` from `operator` inside [`SimWorld`], enforcing L2 modern ammo conservation.
pub fn fire_modern_weapon_system(
    sim: &mut SimWorld,
    operator: EntityId,
    rounds: u32,
) -> Result<ModernAmmoStock, AmmoConservationError> {
    let before = sim
        .get_component::<ModernAmmoStock>(operator)
        .ok_or(AmmoConservationError::MissingAmmoComponent(operator))?;
    let after = before.try_consume_rounds(rounds)?;
    sim.insert_component(operator, after)
        .map_err(|_| AmmoConservationError::MissingAmmoComponent(operator))?;
    Ok(after)
}

/// Builds the whitebox relational IR scene for Mission 01: *《清河驿夜袭》(Night Raid on Qinghe Relay)*.
pub fn build_qinghe_relay_whitebox_ir() -> Result<SceneIrDocument, WorldIrError> {
    let mut operative_overrides = BTreeMap::new();
    operative_overrides.insert("modern_rifle_rounds".to_owned(), IrValue::Int(30));

    let mut sentry_overrides = BTreeMap::new();
    sentry_overrides.insert("lantern_lit".to_owned(), IrValue::Bool(true));

    let doc = SceneIrDocument {
        scene_id: "qinghe_1122_m01_relay_night_raid".to_owned(),
        entities: vec![
            EntityIrNode {
                id: "relay_gatehouse".to_owned(),
                prefab: PrefabRef::try_new("cas://qinghe_1122/song_relay_gatehouse_v1")?,
                placement: PlacementExpr::Facing {
                    base: Box::new(PlacementExpr::BevGrid {
                        cell_x: 0,
                        cell_z: -6,
                        grid_step_um: 4 * MICROMETERS_PER_METER,
                        elevation_um: 0,
                    }),
                    target: FacingTarget::Cardinal(CardinalDirection::SouthPosZ),
                },
                overrides: BTreeMap::new(),
            },
            EntityIrNode {
                id: "jin_gate_sentry".to_owned(),
                prefab: PrefabRef::try_new("cas://qinghe_1122/jin_heavy_sentry_v1")?,
                placement: PlacementExpr::KeepClearWalkway {
                    base: Box::new(PlacementExpr::Facing {
                        base: Box::new(PlacementExpr::OnFloor {
                            x_um: 2 * MICROMETERS_PER_METER,
                            z_um: -20 * MICROMETERS_PER_METER,
                            floor_elevation_um: 0,
                        }),
                        target: FacingTarget::Cardinal(CardinalDirection::SouthPosZ),
                    }),
                    min_clearance_um: MICROMETERS_PER_METER,
                },
                overrides: sentry_overrides,
            },
            EntityIrNode {
                id: "vanguard_scout".to_owned(),
                prefab: PrefabRef::try_new("cas://qinghe_1122/operative_scout_v1")?,
                placement: PlacementExpr::Facing {
                    base: Box::new(PlacementExpr::OnFloor {
                        x_um: 0,
                        z_um: 0,
                        floor_elevation_um: 0,
                    }),
                    target: FacingTarget::LookAtEntity("jin_gate_sentry".to_owned()),
                },
                overrides: operative_overrides,
            },
        ],
    };
    doc.validate()?;
    Ok(doc)
}

/// Instantiates *《清河驿夜袭》* into [`SimWorld`], returning `(scout_entity, sentry_entity)`.
pub fn spawn_qinghe_whitebox_into_sim(
    sim: &mut SimWorld,
) -> Result<(EntityId, EntityId), WorldIrError> {
    let doc = build_qinghe_relay_whitebox_ir()?;
    let placements = doc.resolve_deterministic()?;

    let mut scout = None;
    let mut sentry = None;

    for item in placements {
        let e = sim.spawn();
        sim.insert_component(
            e,
            SimTransform {
                position: item.world_pos,
                yaw_micro_rad: item.yaw_micro_rad,
                pitch_micro_rad: 0,
            },
        )
        .expect("freshly spawned entity is alive");

        if item.id == "vanguard_scout" {
            sim.insert_component(e, ModernAmmoStock::new_expedition_loadout(30))
                .expect("attach ModernAmmoStock");
            scout = Some(e);
        } else if item.id == "jin_gate_sentry" {
            sim.insert_component(
                e,
                SentryVisionInterlock {
                    sight_range_um: 18 * MICROMETERS_PER_METER,
                    half_fov_micro_rad: 610_865, // ~35 deg
                    alertness_permille: 250,
                    floor_cutaway_layer: 0,
                },
            )
            .expect("attach SentryVisionInterlock");
            sentry = Some(e);
        }
    }

    Ok((
        scout.expect("vanguard_scout present"),
        sentry.expect("jin_gate_sentry present"),
    ))
}

/// Runs a deterministic multi-tick tactical simulation burst and returns `(final_tick, blake3_hash)`.
pub fn run_deterministic_stealth_rehearsal() -> (Tick, [u8; 32]) {
    let mut sim = SimWorld::new();
    let mut pres = PresentationWorld::new(WorldPos::ZERO);
    let (scout, _sentry) =
        spawn_qinghe_whitebox_into_sim(&mut sim).expect("spawn Qinghe whitebox mission");

    // Step 3 deterministic ticks firing suppressed single shots (1, 2, 1 rounds -> 26 left).
    for shots in [1_u32, 2, 1] {
        fire_modern_weapon_system(&mut sim, scout, shots).expect("conserved suppressed shot");
        sim.advance_tick().expect("advance simulation tick");
        let view = sim.view();
        let _ = pres.sync_from_sim(&view);
        sim.clear_dirty_tracking();
    }

    (sim.tick(), sim.state_hash_blake3())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modern_ammo_monotonic_depletion_and_conservation_contract() {
        const _: () = {
            assert!(core::mem::align_of::<ModernAmmoStock>() == 8);
            assert!(core::mem::size_of::<ModernAmmoStock>() == 16);
            assert!(core::mem::align_of::<SentryVisionInterlock>() == 8);
            assert!(core::mem::size_of::<SentryVisionInterlock>() == 16);
        };

        let mut sim = SimWorld::new();
        let (scout, _sentry) = spawn_qinghe_whitebox_into_sim(&mut sim).unwrap();

        // Valid monotonic sequence: 30 -> 27 -> 0
        let after_burst = fire_modern_weapon_system(&mut sim, scout, 3).unwrap();
        assert_eq!(after_burst.current_rounds, 27);
        assert_eq!(after_burst.expended_rounds, 3);
        assert!(after_burst.verify_conservation_invariant().is_ok());

        let emptied = fire_modern_weapon_system(&mut sim, scout, 27).unwrap();
        assert_eq!(emptied.current_rounds, 0);
        assert_eq!(emptied.expended_rounds, 30);

        // Dry-fire beyond 0 rounds must reject without mutating state!
        assert_eq!(
            fire_modern_weapon_system(&mut sim, scout, 1),
            Err(AmmoConservationError::DryFireUnderflow {
                requested: 1,
                available: 0,
            })
        );

        // Forged ammo creation in 1122 AD must fail transition check!
        let forged = ModernAmmoStock {
            current_rounds: 31,
            initial_supply_cap: 31,
            expended_rounds: 0,
            _pad: 0,
        };
        assert_eq!(
            ModernAmmoStock::verify_transition(&after_burst, &forged),
            Err(AmmoConservationError::UnauthorizedAmmoCreation {
                previous: 27,
                next: 31,
            })
        );
    }

    #[test]
    fn qinghe_whitebox_rehearsal_produces_stable_blake3_digest() {
        let (tick_a, hash_a) = run_deterministic_stealth_rehearsal();
        let (tick_b, hash_b) = run_deterministic_stealth_rehearsal();
        assert_eq!(tick_a, Tick(3));
        assert_eq!(tick_b, Tick(3));
        assert_eq!(hash_a, hash_b);
    }

    #[test]
    fn qinghe_m01_scene_directory_resolves_deterministically_with_overrides() {
        use nomos_world_ir::SceneVirtualDirectory;

        let mut prefab_files = BTreeMap::new();
        prefab_files.insert(
            "qinghe_prefabs.ron".to_owned(),
            include_str!("../scenes/m01_qinghe_relay/prefabs/qinghe_prefabs.ron").to_owned(),
        );
        let mut layer_files = BTreeMap::new();
        layer_files.insert(
            "01_architecture.ron".to_owned(),
            include_str!("../scenes/m01_qinghe_relay/layers/01_architecture.ron").to_owned(),
        );
        layer_files.insert(
            "02_actors_and_props.ron".to_owned(),
            include_str!("../scenes/m01_qinghe_relay/layers/02_actors_and_props.ron").to_owned(),
        );

        let vdir = SceneVirtualDirectory {
            scene_ron: include_str!("../scenes/m01_qinghe_relay/scene.ron").to_owned(),
            prefab_files,
            layer_files,
        };
        let lock = vdir.resolve().expect("resolve m01_qinghe_relay scene");
        assert!(lock.verify_integrity());
        assert_eq!(lock.scene_id, "qinghe_1122_m01_relay_night_raid");
        assert_eq!(lock.entities.len(), 9);

        let by_id: BTreeMap<&str, _> = lock
            .entities
            .iter()
            .map(|e| (e.id.as_str(), e))
            .collect();

        // Rooftop archer snapped to watchtower_east roof socket at y = 6.5m
        assert_eq!(by_id["watchtower_archer"].world_pos.0.y, 6_500_000);
        // Lantern snapped at torch_socket y = 3.2m with mount_base at -0.25m -> center y = 3.45m
        assert_eq!(by_id["watchtower_lantern"].world_pos.0.y, 3_450_000);
        assert_eq!(
            by_id["watchtower_lantern"].merged_fields.get("lit"),
            Some(&IrValue::Bool(true))
        );
        // Differential override kept prefab default `mass_kg` on supply_crate_01, replaced on ammo_chest_01
        assert_eq!(
            by_id["supply_crate_01"].merged_fields.get("mass_kg"),
            Some(&IrValue::Int(35))
        );
        assert_eq!(
            by_id["ammo_chest_01"].merged_fields.get("mass_kg"),
            Some(&IrValue::Int(18))
        );
        assert_eq!(
            by_id["ammo_chest_01"].merged_fields.get("contents"),
            Some(&IrValue::Symbol("crossbow_bolts".to_owned()))
        );
        // Ammo chest stacked on top of supply crate (bottom y = 0.5, top y = 1.0 -> chest center y = 1.5)
        assert_eq!(by_id["ammo_chest_01"].world_pos.0.y, 1_500_000);
        // Zero raw quaternions anywhere in source layers
        for src in vdir.layer_files.values() {
            assert!(!src.contains("Quat"));
        }
    }
}
