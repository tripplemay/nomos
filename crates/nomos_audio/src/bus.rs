//! Declarative `.audio_bus.ron` mixing graph and deterministic sidechain-ducking mixer state.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{AudioBusChannel, AudioError};

/// Current declarative `.audio_bus.ron` schema version.
pub const AUDIO_BUS_SCHEMA_VERSION: u32 = 1;

/// Maximum permitted linear bus gain in permille (`2000` = `2.0x` / `+6 dB` headroom).
pub const MAX_BUS_GAIN_PERMILLE: u16 = 2000;

/// Single bus node specification in `.audio_bus.ron`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioBusNodeSpec {
    pub channel: AudioBusChannel,
    /// Optional parent bus in the mix routing tree (`None` for `Master`; non-`Master` buses with
    /// `None` default to routing into `AudioBusChannel::Master`).
    #[serde(default)]
    pub parent: Option<AudioBusChannel>,
    /// Nominal linear bus gain in permille (`1000` = unity `0 dB`, `0..=2000`).
    pub gain_permille: u16,
    /// Hard mute flag.
    #[serde(default)]
    pub muted: bool,
    /// Optional primary target bus ducked when this bus has active voices.
    #[serde(default)]
    pub duck_target: Option<AudioBusChannel>,
    /// Optional additional target buses ducked alongside `duck_target`
    /// (e.g. `DialogueVoice` ducking both `MusicScore` and `AmbientEnvironment`).
    #[serde(default)]
    pub extra_duck_targets: Vec<AudioBusChannel>,
    /// Sidechain duck attenuation applied to target buses in permille (`0..=1000`).
    /// For example, `400` reduces target gain by 40% (leaving `60%`).
    #[serde(default)]
    pub duck_amount_permille: u16,
    /// Maximum concurrent voices allowed on this bus (`>= 1`).
    pub max_voices: u16,
}

impl AudioBusNodeSpec {
    /// Returns all unique sidechain duck target channels in deterministic sorted order.
    pub fn all_duck_targets(&self) -> BTreeSet<AudioBusChannel> {
        let mut set = BTreeSet::new();
        if let Some(primary) = self.duck_target {
            set.insert(primary);
        }
        for &extra in &self.extra_duck_targets {
            set.insert(extra);
        }
        set
    }
}

/// Top-level declarative `.audio_bus.ron` mixing graph document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioBusGraphDocument {
    pub schema_version: u32,
    pub graph_name: String,
    pub buses: Vec<AudioBusNodeSpec>,
}

impl AudioBusGraphDocument {
    /// Parses an `.audio_bus.ron` document from RON text and validates routing & gain invariants.
    pub fn from_ron_str(input: &str) -> Result<Self, AudioError> {
        let doc: Self = ron::from_str(input).map_err(|e| AudioError::RonParse(e.to_string()))?;
        doc.validate()?;
        Ok(doc)
    }

    /// Serializes this mixing graph into deterministic pretty-printed RON.
    pub fn to_ron_pretty(&self) -> Result<String, AudioError> {
        let cfg = ron::ser::PrettyConfig::new()
            .depth_limit(8)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, cfg).map_err(|e| AudioError::RonSerialize(e.to_string()))
    }

    /// Validates unique bus channels, acyclic parent routing to `Master`, gain/ducking bounds,
    /// and valid voice budgets.
    pub fn validate(&self) -> Result<(), AudioError> {
        let mut map: BTreeMap<AudioBusChannel, &AudioBusNodeSpec> = BTreeMap::new();
        for bus in &self.buses {
            if map.insert(bus.channel, bus).is_some() {
                return Err(AudioError::DuplicateBus(bus.channel));
            }
            if bus.gain_permille > MAX_BUS_GAIN_PERMILLE {
                return Err(AudioError::InvalidGain {
                    channel: bus.channel,
                    gain: bus.gain_permille,
                });
            }
            if bus.duck_amount_permille > 1000 {
                return Err(AudioError::InvalidDuckAmount {
                    channel: bus.channel,
                    amount: bus.duck_amount_permille,
                });
            }
            if bus.max_voices == 0 {
                return Err(AudioError::InvalidMaxVoices(bus.channel));
            }
            if bus.all_duck_targets().contains(&bus.channel) {
                return Err(AudioError::SelfDucking(bus.channel));
            }
        }

        let Some(master) = map.get(&AudioBusChannel::Master) else {
            return Err(AudioError::MissingMasterBus);
        };
        if master.parent.is_some() {
            return Err(AudioError::InvalidRouting {
                channel: AudioBusChannel::Master,
                reason: "Master bus cannot have a parent".to_owned(),
            });
        }

        // Validate every bus's parent chain terminates at Master with zero cycles and every
        // duck target exists in the graph.
        for (&channel, spec) in &map {
            for target in spec.all_duck_targets() {
                if !map.contains_key(&target) {
                    return Err(AudioError::UnknownBus(target));
                }
            }
            if channel == AudioBusChannel::Master {
                continue;
            }
            let mut visited = BTreeSet::new();
            visited.insert(channel);
            let mut cursor = spec.parent.unwrap_or(AudioBusChannel::Master);
            loop {
                if !map.contains_key(&cursor) {
                    return Err(AudioError::UnknownBus(cursor));
                }
                if !visited.insert(cursor) {
                    return Err(AudioError::InvalidRouting {
                        channel,
                        reason: format!("routing cycle detected at {cursor:?}"),
                    });
                }
                if cursor == AudioBusChannel::Master {
                    break;
                }
                cursor = map[&cursor].parent.unwrap_or(AudioBusChannel::Master);
            }
        }

        Ok(())
    }
}

/// Resolved per-bus gain and voice snapshot computed deterministically by [`AudioMixerState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedBusGain {
    pub channel: AudioBusChannel,
    pub base_gain_permille: u16,
    /// Effective gain after mute, sidechain ducking, and parent bus hierarchy attenuation.
    pub effective_gain_permille: u16,
    /// Combined sidechain duck attenuation applied directly to this bus (`0..=1000`).
    pub applied_duck_permille: u16,
    /// Active voices clamped to `max_voices` (or `0` when muted).
    pub active_voices: u16,
    pub max_voices: u16,
    pub muted: bool,
}

/// Deterministic runtime audio bus mixer resolving effective gains and sidechain ducking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioMixerState {
    buses: BTreeMap<AudioBusChannel, AudioBusNodeSpec>,
    active_voices: BTreeMap<AudioBusChannel, u16>,
    runtime_muted: BTreeMap<AudioBusChannel, bool>,
}

impl AudioMixerState {
    /// Initializes deterministic mixer state from a validated [`AudioBusGraphDocument`].
    pub fn from_document(doc: &AudioBusGraphDocument) -> Result<Self, AudioError> {
        doc.validate()?;
        let mut buses = BTreeMap::new();
        let mut active_voices = BTreeMap::new();
        let mut runtime_muted = BTreeMap::new();
        for spec in &doc.buses {
            buses.insert(spec.channel, spec.clone());
            active_voices.insert(spec.channel, 0);
            runtime_muted.insert(spec.channel, spec.muted);
        }
        Ok(Self {
            buses,
            active_voices,
            runtime_muted,
        })
    }

    /// Sets the number of active voices on `channel`, clamping to `max_voices`.
    /// Returns the clamped active voice count.
    pub fn set_active_voices(
        &mut self,
        channel: AudioBusChannel,
        voices: u16,
    ) -> Result<u16, AudioError> {
        let spec = self.buses.get(&channel).ok_or(AudioError::UnknownBus(channel))?;
        let clamped = voices.min(spec.max_voices);
        self.active_voices.insert(channel, clamped);
        Ok(clamped)
    }

    /// Sets or clears runtime mute on `channel`.
    pub fn set_muted(&mut self, channel: AudioBusChannel, muted: bool) -> Result<(), AudioError> {
        if !self.buses.contains_key(&channel) {
            return Err(AudioError::UnknownBus(channel));
        }
        self.runtime_muted.insert(channel, muted);
        Ok(())
    }

    /// Resolves effective bus gains across the entire mixing graph in pure integer arithmetic
    /// (`u64` half-up permille rounding, 100% deterministic across Native and WASM32).
    pub fn resolve_gains(&self) -> BTreeMap<AudioBusChannel, ResolvedBusGain> {
        // 1. Compute multiplicative sidechain duck scale (in permille, 1000 = unducked) per bus.
        let mut duck_scale: BTreeMap<AudioBusChannel, u64> = self
            .buses
            .keys()
            .map(|&ch| (ch, 1000_u64))
            .collect();

        for (&src_ch, spec) in &self.buses {
            let src_muted = self.runtime_muted.get(&src_ch).copied().unwrap_or(spec.muted);
            let src_voices = if src_muted {
                0
            } else {
                self.active_voices.get(&src_ch).copied().unwrap_or(0).min(spec.max_voices)
            };
            if src_voices == 0 || spec.duck_amount_permille == 0 {
                continue;
            }
            let retain_factor = 1000_u64.saturating_sub(u64::from(spec.duck_amount_permille));
            for target_ch in spec.all_duck_targets() {
                if let Some(scale) = duck_scale.get_mut(&target_ch) {
                    *scale = (*scale * retain_factor + 500) / 1000;
                }
            }
        }

        // 2. Compute local (post-mute, post-duck) gain per bus.
        let mut local_gain: BTreeMap<AudioBusChannel, u64> = BTreeMap::new();
        for (&ch, spec) in &self.buses {
            let muted = self.runtime_muted.get(&ch).copied().unwrap_or(spec.muted);
            let gain = if muted {
                0
            } else {
                let scale = duck_scale[&ch];
                (u64::from(spec.gain_permille) * scale + 500) / 1000
            };
            local_gain.insert(ch, gain);
        }

        // 3. Propagate parent hierarchy attenuation up to Master.
        let mut resolved = BTreeMap::new();
        for (&ch, spec) in &self.buses {
            let muted = self.runtime_muted.get(&ch).copied().unwrap_or(spec.muted);
            let mut effective = local_gain[&ch];
            let mut cursor = ch;
            while cursor != AudioBusChannel::Master {
                let parent = self.buses[&cursor]
                    .parent
                    .unwrap_or(AudioBusChannel::Master);
                let parent_local = local_gain[&parent];
                effective = (effective * parent_local + 500) / 1000;
                cursor = parent;
            }
            let applied_duck_permille = 1000_u16.saturating_sub(duck_scale[&ch] as u16);
            let voices = if muted {
                0
            } else {
                self.active_voices.get(&ch).copied().unwrap_or(0).min(spec.max_voices)
            };

            resolved.insert(
                ch,
                ResolvedBusGain {
                    channel: ch,
                    base_gain_permille: spec.gain_permille,
                    effective_gain_permille: effective.min(u64::from(MAX_BUS_GAIN_PERMILLE)) as u16,
                    applied_duck_permille,
                    active_voices: voices,
                    max_voices: spec.max_voices,
                    muted,
                },
            );
        }
        resolved
    }

    /// Convenience helper returning the resolved effective gain in permille for a single bus.
    pub fn effective_gain_permille(&self, channel: AudioBusChannel) -> Result<u16, AudioError> {
        let gains = self.resolve_gains();
        gains
            .get(&channel)
            .map(|g| g.effective_gain_permille)
            .ok_or(AudioError::UnknownBus(channel))
    }

    /// Computes a deterministic BLAKE3 digest over all resolved bus gains in canonical enum order.
    pub fn mixer_blake3(&self) -> [u8; 32] {
        let gains = self.resolve_gains();
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_AUDIO_MIXER_V1");
        hasher.update(&(gains.len() as u64).to_le_bytes());
        for (ch, g) in &gains {
            let tag = match ch {
                AudioBusChannel::Master => 0_u8,
                AudioBusChannel::TacticalFootstepsAndFoley => 1,
                AudioBusChannel::WeaponBallistics => 2,
                AudioBusChannel::DialogueVoice => 3,
                AudioBusChannel::AmbientEnvironment => 4,
                AudioBusChannel::MusicScore => 5,
            };
            hasher.update(&[tag, u8::from(g.muted)]);
            hasher.update(&g.base_gain_permille.to_le_bytes());
            hasher.update(&g.effective_gain_permille.to_le_bytes());
            hasher.update(&g.applied_duck_permille.to_le_bytes());
            hasher.update(&g.active_voices.to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_BUS_RON: &str = r#"
AudioBusGraphDocument(
    schema_version: 1,
    graph_name: "qinghe_night_raid_mix",
    buses: [
        AudioBusNodeSpec(
            channel: Master,
            gain_permille: 1000,
            muted: false,
            duck_amount_permille: 0,
            max_voices: 64,
        ),
        AudioBusNodeSpec(
            channel: DialogueVoice,
            parent: Some(Master),
            gain_permille: 1000,
            muted: false,
            duck_target: Some(MusicScore),
            extra_duck_targets: [AmbientEnvironment],
            duck_amount_permille: 500,
            max_voices: 4,
        ),
        AudioBusNodeSpec(
            channel: WeaponBallistics,
            parent: Some(Master),
            gain_permille: 1100,
            muted: false,
            duck_target: Some(AmbientEnvironment),
            duck_amount_permille: 200,
            max_voices: 16,
        ),
        AudioBusNodeSpec(
            channel: TacticalFootstepsAndFoley,
            parent: Some(Master),
            gain_permille: 900,
            muted: false,
            duck_amount_permille: 0,
            max_voices: 24,
        ),
        AudioBusNodeSpec(
            channel: AmbientEnvironment,
            parent: Some(Master),
            gain_permille: 800,
            muted: false,
            duck_amount_permille: 0,
            max_voices: 12,
        ),
        AudioBusNodeSpec(
            channel: MusicScore,
            parent: Some(Master),
            gain_permille: 600,
            muted: false,
            duck_amount_permille: 0,
            max_voices: 4,
        ),
    ],
)
"#;

    #[test]
    fn audio_bus_ron_roundtrip_and_sidechain_ducking_math() {
        let doc = AudioBusGraphDocument::from_ron_str(SAMPLE_BUS_RON).unwrap();
        let serialized = doc.to_ron_pretty().unwrap();
        let reparsed = AudioBusGraphDocument::from_ron_str(&serialized).unwrap();
        assert_eq!(doc, reparsed);

        let mut mixer = AudioMixerState::from_document(&doc).unwrap();
        // Idle state: no active dialogue -> zero ducking
        assert_eq!(mixer.effective_gain_permille(AudioBusChannel::MusicScore).unwrap(), 600);
        assert_eq!(
            mixer
                .effective_gain_permille(AudioBusChannel::AmbientEnvironment)
                .unwrap(),
            800
        );

        // Activate DialogueVoice (ducks MusicScore & AmbientEnvironment by 50%)
        let clamped = mixer.set_active_voices(AudioBusChannel::DialogueVoice, 10).unwrap();
        assert_eq!(clamped, 4, "voice budget must clamp to max_voices=4");

        let gains = mixer.resolve_gains();
        assert_eq!(gains[&AudioBusChannel::MusicScore].applied_duck_permille, 500);
        assert_eq!(gains[&AudioBusChannel::MusicScore].effective_gain_permille, 300);
        assert_eq!(gains[&AudioBusChannel::AmbientEnvironment].applied_duck_permille, 500);
        assert_eq!(gains[&AudioBusChannel::AmbientEnvironment].effective_gain_permille, 400);
        // Unrelated bus stays untouched
        assert_eq!(
            gains[&AudioBusChannel::TacticalFootstepsAndFoley].effective_gain_permille,
            900
        );

        // Activate WeaponBallistics simultaneously -> stacks 20% ducking on AmbientEnvironment:
        // 1000 * 0.5 * 0.8 = 400 scale -> applied duck = 600 permille -> 800 * 0.4 = 320!
        mixer.set_active_voices(AudioBusChannel::WeaponBallistics, 2).unwrap();
        let stacked = mixer.resolve_gains();
        assert_eq!(stacked[&AudioBusChannel::AmbientEnvironment].applied_duck_permille, 600);
        assert_eq!(stacked[&AudioBusChannel::AmbientEnvironment].effective_gain_permille, 320);

        // Muting DialogueVoice disables its sidechain ducking!
        mixer.set_muted(AudioBusChannel::DialogueVoice, true).unwrap();
        let after_mute = mixer.resolve_gains();
        assert_eq!(after_mute[&AudioBusChannel::MusicScore].effective_gain_permille, 600);
        // Only WeaponBallistics 20% ducking remains on AmbientEnvironment: 800 * 0.8 = 640
        assert_eq!(
            after_mute[&AudioBusChannel::AmbientEnvironment].effective_gain_permille,
            640
        );

        // Muting Master silences every bus deterministically
        mixer.set_muted(AudioBusChannel::Master, true).unwrap();
        for g in mixer.resolve_gains().values() {
            assert_eq!(g.effective_gain_permille, 0);
        }

        // BLAKE3 mixer digest is repeatable
        let digest_a = mixer.mixer_blake3();
        let digest_b = mixer.mixer_blake3();
        assert_eq!(digest_a, digest_b);
    }

    #[test]
    fn invalid_bus_graphs_are_rejected() {
        let missing_master = AudioBusGraphDocument {
            schema_version: AUDIO_BUS_SCHEMA_VERSION,
            graph_name: "no_master".to_owned(),
            buses: vec![AudioBusNodeSpec {
                channel: AudioBusChannel::MusicScore,
                parent: Some(AudioBusChannel::Master),
                gain_permille: 500,
                muted: false,
                duck_target: None,
                extra_duck_targets: Vec::new(),
                duck_amount_permille: 0,
                max_voices: 4,
            }],
        };
        assert_eq!(missing_master.validate(), Err(AudioError::MissingMasterBus));

        let self_duck = AudioBusGraphDocument {
            schema_version: AUDIO_BUS_SCHEMA_VERSION,
            graph_name: "self_duck".to_owned(),
            buses: vec![
                AudioBusNodeSpec {
                    channel: AudioBusChannel::Master,
                    parent: None,
                    gain_permille: 1000,
                    muted: false,
                    duck_target: None,
                    extra_duck_targets: Vec::new(),
                    duck_amount_permille: 0,
                    max_voices: 32,
                },
                AudioBusNodeSpec {
                    channel: AudioBusChannel::DialogueVoice,
                    parent: Some(AudioBusChannel::Master),
                    gain_permille: 1000,
                    muted: false,
                    duck_target: Some(AudioBusChannel::DialogueVoice),
                    extra_duck_targets: Vec::new(),
                    duck_amount_permille: 300,
                    max_voices: 4,
                },
            ],
        };
        assert_eq!(
            self_duck.validate(),
            Err(AudioError::SelfDucking(AudioBusChannel::DialogueVoice))
        );

        let cyclic = AudioBusGraphDocument {
            schema_version: AUDIO_BUS_SCHEMA_VERSION,
            graph_name: "cyclic".to_owned(),
            buses: vec![
                AudioBusNodeSpec {
                    channel: AudioBusChannel::Master,
                    parent: None,
                    gain_permille: 1000,
                    muted: false,
                    duck_target: None,
                    extra_duck_targets: Vec::new(),
                    duck_amount_permille: 0,
                    max_voices: 32,
                },
                AudioBusNodeSpec {
                    channel: AudioBusChannel::AmbientEnvironment,
                    parent: Some(AudioBusChannel::MusicScore),
                    gain_permille: 800,
                    muted: false,
                    duck_target: None,
                    extra_duck_targets: Vec::new(),
                    duck_amount_permille: 0,
                    max_voices: 8,
                },
                AudioBusNodeSpec {
                    channel: AudioBusChannel::MusicScore,
                    parent: Some(AudioBusChannel::AmbientEnvironment),
                    gain_permille: 800,
                    muted: false,
                    duck_target: None,
                    extra_duck_targets: Vec::new(),
                    duck_amount_permille: 0,
                    max_voices: 8,
                },
            ],
        };
        assert!(matches!(
            cyclic.validate(),
            Err(AudioError::InvalidRouting { .. })
        ));
    }

    #[test]
    fn nested_parent_bus_attenuation_propagates_deterministically() {
        let doc = AudioBusGraphDocument {
            schema_version: AUDIO_BUS_SCHEMA_VERSION,
            graph_name: "nested".to_owned(),
            buses: vec![
                AudioBusNodeSpec {
                    channel: AudioBusChannel::Master,
                    parent: None,
                    gain_permille: 500,
                    muted: false,
                    duck_target: None,
                    extra_duck_targets: Vec::new(),
                    duck_amount_permille: 0,
                    max_voices: 64,
                },
                AudioBusNodeSpec {
                    channel: AudioBusChannel::AmbientEnvironment,
                    parent: Some(AudioBusChannel::Master),
                    gain_permille: 800,
                    muted: false,
                    duck_target: None,
                    extra_duck_targets: Vec::new(),
                    duck_amount_permille: 0,
                    max_voices: 16,
                },
                AudioBusNodeSpec {
                    channel: AudioBusChannel::TacticalFootstepsAndFoley,
                    parent: Some(AudioBusChannel::AmbientEnvironment),
                    gain_permille: 1000,
                    muted: false,
                    duck_target: None,
                    extra_duck_targets: Vec::new(),
                    duck_amount_permille: 0,
                    max_voices: 16,
                },
            ],
        };
        let mixer = AudioMixerState::from_document(&doc).unwrap();
        // Footsteps (1000) -> Ambient (800) -> Master (500) => 400 permille!
        assert_eq!(
            mixer
                .effective_gain_permille(AudioBusChannel::TacticalFootstepsAndFoley)
                .unwrap(),
            400
        );
    }
}
