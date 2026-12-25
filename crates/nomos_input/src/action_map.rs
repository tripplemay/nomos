//! Declarative `.input.ron` [`ActionMapDocument`] schema, validation, and quantization helpers.

use std::collections::BTreeSet;

use nomos_core::math::DetMath;
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};

use crate::{prebuffer::quantize_analog_axis, InputError};

/// Highest valid bit index in [`crate::QuantizedInputFrame::action_buttons_mask`] (`u32` -> `0..=31`).
pub const MAX_ACTION_BIT: u8 = 31;

/// Maximum permitted inner deadzone in permille (`999` = `99.9%`; `1000+` would collapse the axis).
pub const MAX_DEADZONE_PERMILLE: u16 = 999;

/// Maximum permitted sensitivity multiplier in permille (`10_000` = `10.0x`).
pub const MAX_SENSITIVITY_PERMILLE: u16 = 10_000;

/// Keyboard or mouse discrete binding inside `.input.ron`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum KeyBinding {
    Key(String),
    MouseButton(String),
}

/// Gamepad button or thresholded axis binding inside `.input.ron`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum GamepadBinding {
    Button(String),
    AxisPositive(String),
    AxisNegative(String),
}

/// Declarative mapping from one logical action name to a deterministic `action_bit` (`0..=31`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionBindingSpec {
    pub name: String,
    pub action_bit: u8,
    #[serde(default)]
    pub keys: Vec<KeyBinding>,
    #[serde(default)]
    pub gamepad: Vec<GamepadBinding>,
}

/// Deterministic integer-permille analog axis shaping configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalogAxisConfig {
    /// Inner deadzone in permille (`0..=999`, e.g. `150` = `15%`).
    pub deadzone_permille: u16,
    /// Sensitivity scaling factor in permille (`1..=10_000`, `1000` = `1.0x`).
    pub sensitivity_permille: u16,
    /// Optional sign inversion.
    #[serde(default)]
    pub invert: bool,
}

impl Default for AnalogAxisConfig {
    fn default() -> Self {
        Self {
            deadzone_permille: 120,
            sensitivity_permille: 1000,
            invert: false,
        }
    }
}

/// Root `.input.ron` declarative action-map document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionMapDocument {
    pub schema_version: u32,
    pub profile_name: String,
    pub move_axis: AnalogAxisConfig,
    pub aim_axis: AnalogAxisConfig,
    pub actions: Vec<ActionBindingSpec>,
}

impl ActionMapDocument {
    /// Parses a `.input.ron` string and validates all structural and bit-uniqueness invariants.
    pub fn from_ron_str(src: &str) -> Result<Self, InputError> {
        let doc: Self = ron::from_str(src).map_err(|e| InputError::RonDecode(e.to_string()))?;
        doc.validate()?;
        Ok(doc)
    }

    /// Validates and serializes this action map to canonical pretty-printed `.input.ron`.
    pub fn to_ron_pretty(&self) -> Result<String, InputError> {
        self.validate()?;
        let pretty = PrettyConfig::new()
            .struct_names(true)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, pretty).map_err(|e| InputError::RonEncode(e.to_string()))
    }

    /// Validates schema version, deadzone/sensitivity bounds, and unique action names/bits.
    pub fn validate(&self) -> Result<(), InputError> {
        if self.schema_version == 0 {
            return Err(InputError::InvalidActionMap(
                "schema_version must be >= 1".to_owned(),
            ));
        }
        if self.profile_name.trim().is_empty() {
            return Err(InputError::InvalidActionMap(
                "profile_name must not be empty".to_owned(),
            ));
        }
        validate_axis("move_axis", self.move_axis)?;
        validate_axis("aim_axis", self.aim_axis)?;

        let mut seen_bits = BTreeSet::new();
        let mut seen_names = BTreeSet::new();
        for action in &self.actions {
            if action.name.trim().is_empty() {
                return Err(InputError::InvalidActionMap(
                    "action name must not be empty".to_owned(),
                ));
            }
            if action.action_bit > MAX_ACTION_BIT {
                return Err(InputError::ActionBitOutOfRange {
                    action: action.name.clone(),
                    bit: action.action_bit,
                });
            }
            if !seen_bits.insert(action.action_bit) {
                return Err(InputError::DuplicateActionBit {
                    bit: action.action_bit,
                });
            }
            if !seen_names.insert(action.name.as_str()) {
                return Err(InputError::DuplicateActionName {
                    name: action.name.clone(),
                });
            }
            for kb in &action.keys {
                let label = match kb {
                    KeyBinding::Key(s) | KeyBinding::MouseButton(s) => s,
                };
                if label.trim().is_empty() {
                    return Err(InputError::InvalidActionMap(format!(
                        "action `{}` has an empty key binding",
                        action.name
                    )));
                }
            }
            for gb in &action.gamepad {
                let label = match gb {
                    GamepadBinding::Button(s)
                    | GamepadBinding::AxisPositive(s)
                    | GamepadBinding::AxisNegative(s) => s,
                };
                if label.trim().is_empty() {
                    return Err(InputError::InvalidActionMap(format!(
                        "action `{}` has an empty gamepad binding",
                        action.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Looks up the `action_bit` (`0..=31`) assigned to `action_name`.
    #[inline]
    pub fn bit_for_action(&self, action_name: &str) -> Option<u8> {
        self.actions
            .iter()
            .find(|a| a.name == action_name)
            .map(|a| a.action_bit)
    }

    /// Looks up the `u32` bitmask (`1u32 << action_bit`) assigned to `action_name`.
    #[inline]
    pub fn mask_for_action(&self, action_name: &str) -> Option<u32> {
        self.bit_for_action(action_name)
            .filter(|&bit| bit <= MAX_ACTION_BIT)
            .map(|bit| 1u32 << bit)
    }

    /// Quantizes a raw analog movement axis in `[-1.0, 1.0]` using `self.move_axis` deadzone,
    /// sensitivity scaling, and optional inversion.
    pub fn quantize_move_axis(&self, raw: f32) -> i16 {
        let base = quantize_analog_axis(raw, self.move_axis.deadzone_permille);
        let scaled_f = (f32::from(base) * f32::from(self.move_axis.sensitivity_permille)) / 1000.0;
        let signed = if self.move_axis.invert {
            -scaled_f
        } else {
            scaled_f
        };
        (DetMath::round_f32(signed) as i32).clamp(-1000, 1000) as i16
    }

    /// Quantizes a raw aim angular delta (radians) into microradians using `self.aim_axis`
    /// sensitivity and optional inversion.
    pub fn quantize_aim_delta_micro_rad(&self, raw_radians: f32) -> i32 {
        if !raw_radians.is_finite() {
            return 0;
        }
        let scale = f64::from(self.aim_axis.sensitivity_permille) / 1000.0_f64;
        let signed = if self.aim_axis.invert { -1.0_f64 } else { 1.0_f64 };
        let micro_rad = f64::from(raw_radians) * 1_000_000.0_f64 * scale * signed;
        let clamped = micro_rad.clamp(f64::from(i32::MIN), f64::from(i32::MAX));
        DetMath::round_f64(clamped) as i32
    }

    /// Deterministic BLAKE3 digest over the canonical fields of this action map.
    pub fn blake3_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_ACTION_MAP_V1");
        hasher.update(&self.schema_version.to_le_bytes());
        hash_str(&mut hasher, &self.profile_name);
        hash_axis(&mut hasher, self.move_axis);
        hash_axis(&mut hasher, self.aim_axis);
        hasher.update(&(self.actions.len() as u64).to_le_bytes());
        for action in &self.actions {
            hash_str(&mut hasher, &action.name);
            hasher.update(&[action.action_bit]);
            hasher.update(&(action.keys.len() as u64).to_le_bytes());
            for kb in &action.keys {
                match kb {
                    KeyBinding::Key(s) => {
                        hasher.update(&[0]);
                        hash_str(&mut hasher, s);
                    }
                    KeyBinding::MouseButton(s) => {
                        hasher.update(&[1]);
                        hash_str(&mut hasher, s);
                    }
                }
            }
            hasher.update(&(action.gamepad.len() as u64).to_le_bytes());
            for gb in &action.gamepad {
                match gb {
                    GamepadBinding::Button(s) => {
                        hasher.update(&[0]);
                        hash_str(&mut hasher, s);
                    }
                    GamepadBinding::AxisPositive(s) => {
                        hasher.update(&[1]);
                        hash_str(&mut hasher, s);
                    }
                    GamepadBinding::AxisNegative(s) => {
                        hasher.update(&[2]);
                        hash_str(&mut hasher, s);
                    }
                }
            }
        }
        *hasher.finalize().as_bytes()
    }

    /// Genre-agnostic default keyboard/mouse + gamepad action map profile.
    pub fn default_profile() -> Self {
        Self {
            schema_version: 1,
            profile_name: "nomos_default".to_owned(),
            move_axis: AnalogAxisConfig {
                deadzone_permille: 120,
                sensitivity_permille: 1000,
                invert: false,
            },
            aim_axis: AnalogAxisConfig {
                deadzone_permille: 80,
                sensitivity_permille: 1000,
                invert: false,
            },
            actions: vec![
                ActionBindingSpec {
                    name: "primary_action".to_owned(),
                    action_bit: 0,
                    keys: vec![KeyBinding::MouseButton("Left".to_owned())],
                    gamepad: vec![GamepadBinding::AxisPositive("RightTrigger".to_owned())],
                },
                ActionBindingSpec {
                    name: "secondary_action".to_owned(),
                    action_bit: 1,
                    keys: vec![KeyBinding::MouseButton("Right".to_owned())],
                    gamepad: vec![GamepadBinding::AxisPositive("LeftTrigger".to_owned())],
                },
                ActionBindingSpec {
                    name: "jump".to_owned(),
                    action_bit: 2,
                    keys: vec![KeyBinding::Key("Space".to_owned())],
                    gamepad: vec![GamepadBinding::Button("South".to_owned())],
                },
                ActionBindingSpec {
                    name: "crouch".to_owned(),
                    action_bit: 3,
                    keys: vec![KeyBinding::Key("ControlLeft".to_owned())],
                    gamepad: vec![GamepadBinding::Button("East".to_owned())],
                },
                ActionBindingSpec {
                    name: "interact".to_owned(),
                    action_bit: 4,
                    keys: vec![KeyBinding::Key("KeyE".to_owned())],
                    gamepad: vec![GamepadBinding::Button("West".to_owned())],
                },
            ],
        }
    }
}

fn validate_axis(field: &'static str, axis: AnalogAxisConfig) -> Result<(), InputError> {
    if axis.deadzone_permille > MAX_DEADZONE_PERMILLE {
        return Err(InputError::DeadzoneOutOfRange {
            axis: field,
            deadzone_permille: axis.deadzone_permille,
        });
    }
    if axis.sensitivity_permille == 0 || axis.sensitivity_permille > MAX_SENSITIVITY_PERMILLE {
        return Err(InputError::SensitivityOutOfRange {
            axis: field,
            sensitivity_permille: axis.sensitivity_permille,
        });
    }
    Ok(())
}

#[inline]
fn hash_str(hasher: &mut blake3::Hasher, s: &str) {
    hasher.update(&(s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

#[inline]
fn hash_axis(hasher: &mut blake3::Hasher, axis: AnalogAxisConfig) {
    hasher.update(&axis.deadzone_permille.to_le_bytes());
    hasher.update(&axis.sensitivity_permille.to_le_bytes());
    hasher.update(&[u8::from(axis.invert)]);
}
