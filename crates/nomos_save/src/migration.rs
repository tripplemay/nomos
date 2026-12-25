//! Deterministic Savegame Envelope & Chained Schema Migration Registry.
//!
//! Enforces BLAKE3 tamper detection prior to any deserialization or schema transformation,
//! executes deterministic single-hop (`v -> v + 1`) migration chains over canonical
//! `BTreeMap`-ordered RON payloads, and re-stamps the upgraded [`SaveSnapshotHeader`].

use core::fmt;
use std::collections::BTreeMap;

use nomos_core::{Tick, WorldPos};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Deterministic savegame envelope header stamped with schema version, simulation tick,
/// cartridge identifier, and 32-byte BLAKE3 payload digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveSnapshotHeader {
    pub format_version: u32,
    pub saved_at_tick: Tick,
    pub cartridge_id: String,
    pub state_blake3: [u8; 32],
}

impl SaveSnapshotHeader {
    /// Stamps a [`SaveSnapshotHeader`] over a serialized deterministic state payload.
    pub fn from_payload(
        format_version: u32,
        saved_at_tick: Tick,
        cartridge_id: impl Into<String>,
        payload: &[u8],
    ) -> Self {
        Self {
            format_version,
            saved_at_tick,
            cartridge_id: cartridge_id.into(),
            state_blake3: *blake3::hash(payload).as_bytes(),
        }
    }

    /// Verifies that `payload` matches the recorded BLAKE3 digest.
    #[inline]
    pub fn verify_payload(&self, payload: &[u8]) -> bool {
        *blake3::hash(payload).as_bytes() == self.state_blake3
    }
}

/// Deterministic typed value stored inside a [`SaveGamePayload`].
///
/// Deliberately excludes raw floating-point types (`f32`/`f64`) so savegame state and RON
/// digests remain 100% cross-platform bit-exact across Native ARM64, x86_64, and `wasm32`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SaveFieldValue {
    Bool(bool),
    I64(i64),
    U64(u64),
    String(String),
    WorldPos(WorldPos),
    Bytes(Vec<u8>),
}

/// Deterministic key-value savegame payload backed by a sorted `BTreeMap` (zero `HashMap`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveGamePayload {
    pub fields: BTreeMap<String, SaveFieldValue>,
}

impl SaveGamePayload {
    /// Creates an empty [`SaveGamePayload`].
    #[inline]
    pub fn new() -> Self {
        Self {
            fields: BTreeMap::new(),
        }
    }

    /// Inserts or replaces a typed field value.
    #[inline]
    pub fn insert(
        &mut self,
        key: impl Into<String>,
        value: SaveFieldValue,
    ) -> Option<SaveFieldValue> {
        self.fields.insert(key.into(), value)
    }

    /// Looks up a field value by key.
    #[inline]
    pub fn get(&self, key: &str) -> Option<&SaveFieldValue> {
        self.fields.get(key)
    }

    /// Removes and returns a field value by key.
    #[inline]
    pub fn remove(&mut self, key: &str) -> Option<SaveFieldValue> {
        self.fields.remove(key)
    }

    /// Returns `true` iff `key` exists in this payload.
    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.fields.contains_key(key)
    }

    /// Number of fields stored in this payload.
    #[inline]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Returns `true` iff no fields are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Serializes this payload into canonical cross-platform RON (`\n` line endings, sorted keys).
    pub fn to_canonical_ron(&self) -> Result<String, SaveMigrationError> {
        ron::ser::to_string_pretty(self, canonical_ron_config())
            .map_err(|e| SaveMigrationError::SerializationError(e.to_string()))
    }

    /// Parses a [`SaveGamePayload`] from RON text.
    pub fn from_ron(payload_ron: &str) -> Result<Self, SaveMigrationError> {
        ron::from_str(payload_ron)
            .map_err(|e| SaveMigrationError::CorruptedPayloadRon(e.to_string()))
    }

    /// Computes the deterministic 32-byte BLAKE3 digest of this payload's canonical RON representation.
    pub fn state_blake3(&self) -> Result<[u8; 32], SaveMigrationError> {
        let canonical = self.to_canonical_ron()?;
        Ok(*blake3::hash(canonical.as_bytes()).as_bytes())
    }
}

/// Self-verifying deterministic savegame envelope combining [`SaveSnapshotHeader`] with RON payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveEnvelope {
    pub header: SaveSnapshotHeader,
    pub payload_ron: String,
}

impl SaveEnvelope {
    /// Serializes `payload` to canonical RON and seals it with a BLAKE3-stamped [`SaveSnapshotHeader`].
    pub fn seal(
        format_version: u32,
        saved_at_tick: Tick,
        cartridge_id: impl Into<String>,
        payload: &SaveGamePayload,
    ) -> Result<Self, SaveMigrationError> {
        let payload_ron = payload.to_canonical_ron()?;
        let header = SaveSnapshotHeader::from_payload(
            format_version,
            saved_at_tick,
            cartridge_id,
            payload_ron.as_bytes(),
        );
        Ok(Self {
            header,
            payload_ron,
        })
    }

    /// Verifies the BLAKE3 integrity digest of `payload_ron` against `header.state_blake3`.
    pub fn verify_integrity(&self) -> Result<(), SaveMigrationError> {
        let actual = *blake3::hash(self.payload_ron.as_bytes()).as_bytes();
        if actual != self.header.state_blake3 {
            return Err(SaveMigrationError::IntegrityMismatch {
                expected: self.header.state_blake3,
                actual,
            });
        }
        Ok(())
    }

    /// Verifies BLAKE3 integrity first, then decodes and returns the [`SaveGamePayload`].
    pub fn decode_verified_payload(&self) -> Result<SaveGamePayload, SaveMigrationError> {
        self.verify_integrity()?;
        SaveGamePayload::from_ron(&self.payload_ron)
    }

    /// Serializes the full [`SaveEnvelope`] (header + payload) into canonical RON text.
    pub fn to_canonical_ron(&self) -> Result<String, SaveMigrationError> {
        ron::ser::to_string_pretty(self, canonical_ron_config())
            .map_err(|e| SaveMigrationError::SerializationError(e.to_string()))
    }

    /// Deserializes a [`SaveEnvelope`] from RON text (call [`Self::verify_integrity`] or
    /// [`SaveMigrationRegistry::migrate`] to validate integrity).
    pub fn from_ron(envelope_ron: &str) -> Result<Self, SaveMigrationError> {
        ron::from_str(envelope_ron)
            .map_err(|e| SaveMigrationError::CorruptedPayloadRon(e.to_string()))
    }
}

/// Errors produced during savegame integrity checks, RON parsing, or chained schema migrations.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SaveMigrationError {
    #[error("save payload BLAKE3 integrity mismatch (tampered or corrupted save)")]
    IntegrityMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    #[error("corrupted save RON payload: {0}")]
    CorruptedPayloadRon(String),
    #[error("failed to serialize save RON payload: {0}")]
    SerializationError(String),
    #[error("schema version {0} cannot be incremented without u32 overflow")]
    VersionOverflow(u32),
    #[error("migration step must advance by exactly +1 (got v{from_version} -> v{to_version})")]
    NonConsecutiveStep { from_version: u32, to_version: u32 },
    #[error("duplicate migration step registered for source schema v{0}")]
    DuplicateMigrationStep(u32),
    #[error("missing migration step v{from_version} -> v{to_version}")]
    MissingMigrationStep { from_version: u32, to_version: u32 },
    #[error("cannot downgrade save schema from v{from_version} to v{target_version}")]
    DowngradeNotSupported {
        from_version: u32,
        target_version: u32,
    },
    #[error("migration step v{from_version} -> v{to_version} failed: {reason}")]
    StepFailed {
        from_version: u32,
        to_version: u32,
        reason: String,
    },
    #[error("missing required field '{field}' during schema migration")]
    MissingField { field: String },
    #[error("field '{field}' has unexpected type (expected {expected})")]
    FieldTypeMismatch {
        field: String,
        expected: &'static str,
    },
    #[error("integer overflow while converting field '{field}'")]
    NumericOverflow { field: String },
}

type MigrationTransformBox =
    Box<dyn Fn(&mut SaveGamePayload) -> Result<(), SaveMigrationError> + Send + Sync>;

/// Single deterministic schema migration step upgrading `from_version -> from_version + 1`.
pub struct MigrationStep {
    pub from_version: u32,
    pub to_version: u32,
    pub description: String,
    transform: MigrationTransformBox,
}

impl fmt::Debug for MigrationStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MigrationStep")
            .field("from_version", &self.from_version)
            .field("to_version", &self.to_version)
            .field("description", &self.description)
            .finish()
    }
}

impl MigrationStep {
    /// Constructs a single-hop (`from_version -> from_version + 1`) deterministic [`MigrationStep`].
    pub fn new<F>(
        from_version: u32,
        description: impl Into<String>,
        transform: F,
    ) -> Result<Self, SaveMigrationError>
    where
        F: Fn(&mut SaveGamePayload) -> Result<(), SaveMigrationError> + Send + Sync + 'static,
    {
        let to_version = from_version
            .checked_add(1)
            .ok_or(SaveMigrationError::VersionOverflow(from_version))?;
        Ok(Self {
            from_version,
            to_version,
            description: description.into(),
            transform: Box::new(transform),
        })
    }

    /// Executes this migration step in-place on `payload`.
    pub fn apply(&self, payload: &mut SaveGamePayload) -> Result<(), SaveMigrationError> {
        (self.transform)(payload)
    }
}

/// Audit record of one applied hop inside [`MigrationOutcome`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedMigrationStep {
    pub from_version: u32,
    pub to_version: u32,
    pub description: String,
}

/// Complete verified result produced by [`SaveMigrationRegistry::migrate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MigrationOutcome {
    /// Newly sealed [`SaveEnvelope`] at `target_version` with fresh BLAKE3 digest.
    pub envelope: SaveEnvelope,
    /// Decoded post-migration [`SaveGamePayload`].
    pub payload: SaveGamePayload,
    /// Ordered audit trail of single-hop steps applied (`v_from -> ... -> v_target`).
    pub applied_steps: Vec<AppliedMigrationStep>,
    /// Verified BLAKE3 digest of the original input save payload.
    pub original_blake3: [u8; 32],
    /// Newly stamped BLAKE3 digest of the migrated output save payload.
    pub migrated_blake3: [u8; 32],
}

/// Deterministic registry of chained `v_from -> v_from + 1` savegame schema migrations.
#[derive(Default, Debug)]
pub struct SaveMigrationRegistry {
    steps: BTreeMap<u32, MigrationStep>,
}

impl SaveMigrationRegistry {
    /// Creates an empty [`SaveMigrationRegistry`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a single-hop [`MigrationStep`] (`from_version -> from_version + 1`).
    pub fn register(&mut self, step: MigrationStep) -> Result<(), SaveMigrationError> {
        let expected_to = step
            .from_version
            .checked_add(1)
            .ok_or(SaveMigrationError::VersionOverflow(step.from_version))?;
        if step.to_version != expected_to {
            return Err(SaveMigrationError::NonConsecutiveStep {
                from_version: step.from_version,
                to_version: step.to_version,
            });
        }
        if self.steps.contains_key(&step.from_version) {
            return Err(SaveMigrationError::DuplicateMigrationStep(
                step.from_version,
            ));
        }
        self.steps.insert(step.from_version, step);
        Ok(())
    }

    /// Convenience helper to construct and register a `from_version -> from_version + 1` step.
    pub fn register_fn<F>(
        &mut self,
        from_version: u32,
        description: impl Into<String>,
        transform: F,
    ) -> Result<(), SaveMigrationError>
    where
        F: Fn(&mut SaveGamePayload) -> Result<(), SaveMigrationError> + Send + Sync + 'static,
    {
        let step = MigrationStep::new(from_version, description, transform)?;
        self.register(step)
    }

    /// Returns all registered `(from_version, to_version)` hops in ascending version order.
    pub fn registered_hops(&self) -> Vec<(u32, u32)> {
        self.steps
            .values()
            .map(|s| (s.from_version, s.to_version))
            .collect()
    }

    /// Returns `true` iff a contiguous upgrade path exists from `from_version` to `target_version`.
    pub fn can_migrate(&self, from_version: u32, target_version: u32) -> bool {
        if from_version > target_version {
            return false;
        }
        (from_version..target_version).all(|v| self.steps.contains_key(&v))
    }

    /// Verifies `envelope`'s BLAKE3 digest, executes all chained `v -> v + 1` migration steps
    /// up to `target_version`, and re-stamps a fresh [`SaveSnapshotHeader`] BLAKE3 digest.
    pub fn migrate(
        &self,
        envelope: &SaveEnvelope,
        target_version: u32,
    ) -> Result<MigrationOutcome, SaveMigrationError> {
        // 1. Always verify BLAKE3 integrity BEFORE parsing or migrating (rejects tampered saves).
        envelope.verify_integrity()?;
        let original_blake3 = envelope.header.state_blake3;

        let from_version = envelope.header.format_version;
        if from_version > target_version {
            return Err(SaveMigrationError::DowngradeNotSupported {
                from_version,
                target_version,
            });
        }

        // 2. Verify the entire contiguous migration chain before mutating state.
        for v in from_version..target_version {
            if !self.steps.contains_key(&v) {
                return Err(SaveMigrationError::MissingMigrationStep {
                    from_version: v,
                    to_version: v + 1,
                });
            }
        }

        // 3. Parse verified RON payload.
        let mut payload = SaveGamePayload::from_ron(&envelope.payload_ron)?;

        // 4. Execute multi-hop migration chain deterministically in ascending version order.
        if from_version == target_version {
            return Ok(MigrationOutcome {
                envelope: envelope.clone(),
                payload,
                applied_steps: Vec::new(),
                original_blake3,
                migrated_blake3: original_blake3,
            });
        }

        let mut applied_steps = Vec::with_capacity((target_version - from_version) as usize);
        for v in from_version..target_version {
            let step = &self.steps[&v];
            step.apply(&mut payload).map_err(|err| match err {
                SaveMigrationError::StepFailed { .. } => err,
                other => SaveMigrationError::StepFailed {
                    from_version: step.from_version,
                    to_version: step.to_version,
                    reason: other.to_string(),
                },
            })?;
            applied_steps.push(AppliedMigrationStep {
                from_version: step.from_version,
                to_version: step.to_version,
                description: step.description.clone(),
            });
        }

        // 5. Re-serialize and re-stamp the upgraded SaveSnapshotHeader BLAKE3 digest.
        let upgraded = SaveEnvelope::seal(
            target_version,
            envelope.header.saved_at_tick,
            envelope.header.cartridge_id.clone(),
            &payload,
        )?;
        let migrated_blake3 = upgraded.header.state_blake3;

        Ok(MigrationOutcome {
            envelope: upgraded,
            payload,
            applied_steps,
            original_blake3,
            migrated_blake3,
        })
    }

    /// Convenience wrapper around [`Self::migrate`] returning only the upgraded [`SaveEnvelope`].
    pub fn migrate_envelope(
        &self,
        envelope: &SaveEnvelope,
        target_version: u32,
    ) -> Result<SaveEnvelope, SaveMigrationError> {
        Ok(self.migrate(envelope, target_version)?.envelope)
    }
}

/// Helper: renames a deprecated field key inside `payload`.
pub fn rename_field(
    payload: &mut SaveGamePayload,
    old_key: &str,
    new_key: &str,
) -> Result<(), SaveMigrationError> {
    let val = payload
        .remove(old_key)
        .ok_or_else(|| SaveMigrationError::MissingField {
            field: old_key.to_owned(),
        })?;
    payload.insert(new_key, val);
    Ok(())
}

/// Helper: injects `default_value` under `key` only if `key` is absent.
/// Returns `true` if the default was inserted.
pub fn inject_default_field(
    payload: &mut SaveGamePayload,
    key: impl Into<String>,
    default_value: SaveFieldValue,
) -> bool {
    let key_str = key.into();
    if payload.contains_key(&key_str) {
        false
    } else {
        payload.insert(key_str, default_value);
        true
    }
}

/// Helper: converts three legacy integer-meter `I64` coordinate fields into a single
/// authoritative micrometer [`WorldPos`] field, removing the legacy keys.
pub fn convert_legacy_meters_xyz_to_world_pos(
    payload: &mut SaveGamePayload,
    x_key: &str,
    y_key: &str,
    z_key: &str,
    target_key: &str,
) -> Result<WorldPos, SaveMigrationError> {
    let x_m = take_i64_field(payload, x_key)?;
    let y_m = take_i64_field(payload, y_key)?;
    let z_m = take_i64_field(payload, z_key)?;
    let world_pos =
        WorldPos::from_meters_i64(x_m, y_m, z_m).ok_or_else(|| SaveMigrationError::NumericOverflow {
            field: target_key.to_owned(),
        })?;
    payload.insert(target_key, SaveFieldValue::WorldPos(world_pos));
    Ok(world_pos)
}

fn take_i64_field(payload: &mut SaveGamePayload, key: &str) -> Result<i64, SaveMigrationError> {
    match payload.remove(key) {
        Some(SaveFieldValue::I64(v)) => Ok(v),
        Some(_) => Err(SaveMigrationError::FieldTypeMismatch {
            field: key.to_owned(),
            expected: "SaveFieldValue::I64",
        }),
        None => Err(SaveMigrationError::MissingField {
            field: key.to_owned(),
        }),
    }
}

#[inline]
fn canonical_ron_config() -> ron::ser::PrettyConfig {
    ron::ser::PrettyConfig::new()
        .depth_limit(16)
        .separate_tuple_members(false)
        .enumerate_arrays(false)
        .new_line("\n".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_v1_to_v3_registry() -> SaveMigrationRegistry {
        let mut reg = SaveMigrationRegistry::new();

        // v1 -> v2: Convert legacy integer-meter player_x_m/y_m/z_m into authoritative micrometer WorldPos
        // and rename deprecated key "ammo_cnt" -> "bolt_quiver_rounds".
        reg.register_fn(
            1,
            "Convert legacy meter coords to micrometer WorldPos & rename ammo_cnt",
            |payload| {
                convert_legacy_meters_xyz_to_world_pos(
                    payload,
                    "player_x_m",
                    "player_y_m",
                    "player_z_m",
                    "player_world_pos",
                )?;
                rename_field(payload, "ammo_cnt", "bolt_quiver_rounds")?;
                Ok(())
            },
        )
        .expect("register v1->v2");

        // v2 -> v3: Inject new default tactical alert/save-schema fields and upgrade flag.
        reg.register_fn(
            2,
            "Inject stealth_alert_level default, ironman_mode flag, and causal ledger bytes",
            |payload| {
                inject_default_field(payload, "stealth_alert_level", SaveFieldValue::U64(0));
                inject_default_field(payload, "ironman_mode", SaveFieldValue::Bool(false));
                inject_default_field(
                    payload,
                    "causal_ledger_magic",
                    SaveFieldValue::Bytes(vec![0x4e, 0x4f, 0x4d, 0x53]),
                );
                Ok(())
            },
        )
        .expect("register v2->v3");

        reg
    }

    fn sample_v1_envelope() -> SaveEnvelope {
        let mut payload = SaveGamePayload::new();
        payload.insert("player_x_m", SaveFieldValue::I64(128));
        payload.insert("player_y_m", SaveFieldValue::I64(4));
        payload.insert("player_z_m", SaveFieldValue::I64(-320));
        payload.insert("ammo_cnt", SaveFieldValue::U64(18));
        payload.insert(
            "chapter_id",
            SaveFieldValue::String("m01_qinghe_relay".to_owned()),
        );
        payload.insert("hardcore", SaveFieldValue::Bool(true));

        SaveEnvelope::seal(1, Tick(4_200), "cartridge_tactical_stealth", &payload)
            .expect("seal v1 envelope")
    }

    #[test]
    fn chained_v1_to_v3_migration_transforms_payload_and_restamps_blake3() {
        let registry = build_v1_to_v3_registry();
        assert!(registry.can_migrate(1, 3));
        assert!(!registry.can_migrate(1, 4));
        assert_eq!(registry.registered_hops(), vec![(1, 2), (2, 3)]);

        let v1 = sample_v1_envelope();
        assert_eq!(v1.header.format_version, 1);
        assert!(v1.verify_integrity().is_ok());

        let outcome = registry
            .migrate(&v1, 3)
            .expect("v1 -> v2 -> v3 migration succeeds");

        // Header upgraded to v3, original tick & cartridge preserved, new BLAKE3 stamped & valid!
        assert_eq!(outcome.envelope.header.format_version, 3);
        assert_eq!(outcome.envelope.header.saved_at_tick, Tick(4_200));
        assert_eq!(
            outcome.envelope.header.cartridge_id,
            "cartridge_tactical_stealth"
        );
        assert_ne!(outcome.original_blake3, outcome.migrated_blake3);
        assert_eq!(
            outcome.envelope.header.state_blake3,
            outcome.migrated_blake3
        );
        assert!(outcome.envelope.verify_integrity().is_ok());
        assert_eq!(outcome.applied_steps.len(), 2);
        assert_eq!(outcome.applied_steps[0].from_version, 1);
        assert_eq!(outcome.applied_steps[0].to_version, 2);
        assert_eq!(outcome.applied_steps[1].from_version, 2);
        assert_eq!(outcome.applied_steps[1].to_version, 3);

        // Verify transformed fields: meter coords -> micrometer WorldPos, renamed key, injected defaults.
        assert!(!outcome.payload.contains_key("player_x_m"));
        assert!(!outcome.payload.contains_key("player_y_m"));
        assert!(!outcome.payload.contains_key("player_z_m"));
        assert!(!outcome.payload.contains_key("ammo_cnt"));
        assert_eq!(
            outcome.payload.get("player_world_pos"),
            Some(&SaveFieldValue::WorldPos(
                WorldPos::from_meters_i64(128, 4, -320).unwrap()
            ))
        );
        assert_eq!(
            outcome.payload.get("bolt_quiver_rounds"),
            Some(&SaveFieldValue::U64(18))
        );
        assert_eq!(
            outcome.payload.get("stealth_alert_level"),
            Some(&SaveFieldValue::U64(0))
        );
        assert_eq!(
            outcome.payload.get("ironman_mode"),
            Some(&SaveFieldValue::Bool(false))
        );
        assert_eq!(
            outcome.payload.get("causal_ledger_magic"),
            Some(&SaveFieldValue::Bytes(vec![0x4e, 0x4f, 0x4d, 0x53]))
        );
        assert_eq!(
            outcome.payload.get("chapter_id"),
            Some(&SaveFieldValue::String("m01_qinghe_relay".to_owned()))
        );
    }

    #[test]
    fn migration_rejects_tampered_payload_before_running_steps() {
        let registry = build_v1_to_v3_registry();
        let mut tampered = sample_v1_envelope();

        // Tamper with ammo count inside payload_ron without updating header.state_blake3.
        tampered.payload_ron = tampered.payload_ron.replace("U64(18)", "U64(9999)");
        assert!(!tampered
            .header
            .verify_payload(tampered.payload_ron.as_bytes()));

        let err = registry
            .migrate(&tampered, 3)
            .expect_err("tampered save MUST be rejected");
        assert!(matches!(err, SaveMigrationError::IntegrityMismatch { .. }));

        // Even a no-op same-version migration (v1 -> v1) must reject tampered payloads!
        let err_noop = registry
            .migrate(&tampered, 1)
            .expect_err("tampered save MUST fail even on same version");
        assert!(matches!(
            err_noop,
            SaveMigrationError::IntegrityMismatch { .. }
        ));
    }

    #[test]
    fn deterministic_ron_round_trip_and_error_guards() {
        let registry = build_v1_to_v3_registry();
        let v1_a = sample_v1_envelope();
        let v1_b = sample_v1_envelope();

        // Canonical RON and BLAKE3 are 100% bit-identical across runs.
        let out_a = registry.migrate(&v1_a, 3).expect("migrate A");
        let out_b = registry.migrate(&v1_b, 3).expect("migrate B");
        assert_eq!(out_a.envelope.payload_ron, out_b.envelope.payload_ron);
        assert_eq!(out_a.migrated_blake3, out_b.migrated_blake3);

        // Full SaveEnvelope RON serialization round-trip preserves every variant including Bytes & WorldPos.
        let serialized_envelope = out_a
            .envelope
            .to_canonical_ron()
            .expect("serialize envelope");
        let deserialized_envelope =
            SaveEnvelope::from_ron(&serialized_envelope).expect("deserialize envelope");
        assert_eq!(deserialized_envelope, out_a.envelope);
        let decoded = deserialized_envelope
            .decode_verified_payload()
            .expect("decode verified payload");
        assert_eq!(decoded, out_a.payload);

        // Missing hop & downgrade & duplicate registration guards.
        assert_eq!(
            registry.migrate(&out_a.envelope, 4),
            Err(SaveMigrationError::MissingMigrationStep {
                from_version: 3,
                to_version: 4,
            })
        );
        assert_eq!(
            registry.migrate(&out_a.envelope, 2),
            Err(SaveMigrationError::DowngradeNotSupported {
                from_version: 3,
                target_version: 2,
            })
        );
        let mut dup_reg = build_v1_to_v3_registry();
        assert_eq!(
            dup_reg.register_fn(1, "duplicate", |_| Ok(())),
            Err(SaveMigrationError::DuplicateMigrationStep(1))
        );

        // Same-version verified no-op preserves exact envelope & BLAKE3 digest.
        let noop = registry.migrate(&out_a.envelope, 3).expect("v3->v3 no-op");
        assert!(noop.applied_steps.is_empty());
        assert_eq!(noop.original_blake3, noop.migrated_blake3);
        assert_eq!(noop.envelope, out_a.envelope);

        // Syntactically corrupted RON (even with matching header digest) returns CorruptedPayloadRon.
        let bad_ron = "(((not valid ron";
        let corrupted_env = SaveEnvelope {
            header: SaveSnapshotHeader::from_payload(1, Tick(1), "test", bad_ron.as_bytes()),
            payload_ron: bad_ron.to_owned(),
        };
        assert!(matches!(
            registry.migrate(&corrupted_env, 2),
            Err(SaveMigrationError::CorruptedPayloadRon(_))
        ));

        // Legacy meter-to-micrometer overflow returns typed StepFailed instead of wrapping/panicking.
        let mut overflow_payload = SaveGamePayload::new();
        overflow_payload.insert("player_x_m", SaveFieldValue::I64(i64::MAX));
        overflow_payload.insert("player_y_m", SaveFieldValue::I64(0));
        overflow_payload.insert("player_z_m", SaveFieldValue::I64(0));
        overflow_payload.insert("ammo_cnt", SaveFieldValue::U64(1));
        let overflow_env =
            SaveEnvelope::seal(1, Tick(10), "test", &overflow_payload).expect("seal overflow");
        assert!(matches!(
            registry.migrate(&overflow_env, 3),
            Err(SaveMigrationError::StepFailed {
                from_version: 1,
                to_version: 2,
                ..
            })
        ));
    }
}
