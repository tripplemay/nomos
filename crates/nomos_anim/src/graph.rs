//! Declarative `.animgraph.ron` document, deterministic layered bone-mask blending,
//! and tick-exact root motion extraction.

use std::collections::BTreeMap;

use nomos_core::{math::DetMath, Tick};
use serde::{Deserialize, Serialize};

use crate::rig::{BoneLocalTransform, EvaluatedBonePose, EvaluatedSkeletonPose, SkeletonRig};
use crate::{AnimError, DeterministicRootMotionStep};

/// `π` in microradians (`3,141,593`).
const PI_MICRO_RAD: i64 = 3_141_593;

/// `2π` in microradians (`6,283,185`).
const TAU_MICRO_RAD: i64 = 6_283_185;

/// Single sparse animation keyframe sampled at `tick_offset`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnimKeyframe {
    pub tick_offset: u32,
    /// Sparse per-bone local transform overrides (omitted bones retain bind pose).
    pub bone_transforms: BTreeMap<u16, BoneLocalTransform>,
    /// Authoritative clip-space root position at this keyframe in micrometers.
    pub root_pos_um: [i64; 3],
    /// Authoritative clip-space root yaw around `+Y` in microradians.
    pub root_yaw_micro_rad: i32,
}

/// Declarative animation clip authored inside `.animgraph.ron`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnimClipSpec {
    pub clip_id: String,
    pub sample_rate_hz: u32,
    pub duration_ticks: u32,
    pub looping: bool,
    pub keyframes: Vec<AnimKeyframe>,
}

impl AnimClipSpec {
    /// Validates clip metadata, strictly increasing keyframe ticks, and bone index bounds.
    pub fn validate(&self, bone_count: usize) -> Result<(), AnimError> {
        if self.clip_id.is_empty() {
            return Err(AnimError::InvalidClip("clip_id cannot be empty".to_owned()));
        }
        if self.sample_rate_hz == 0 {
            return Err(AnimError::InvalidClip(format!(
                "clip '{}': sample_rate_hz must be > 0",
                self.clip_id
            )));
        }
        if self.duration_ticks == 0 {
            return Err(AnimError::InvalidClip(format!(
                "clip '{}': duration_ticks must be > 0",
                self.clip_id
            )));
        }
        if self.keyframes.is_empty() {
            return Err(AnimError::InvalidClip(format!(
                "clip '{}': must have at least one keyframe",
                self.clip_id
            )));
        }
        let mut prev_tick: Option<u32> = None;
        for kf in &self.keyframes {
            if let Some(prev) = prev_tick {
                if kf.tick_offset <= prev {
                    return Err(AnimError::InvalidClip(format!(
                        "clip '{}': keyframe tick_offset {} must be strictly greater than {}",
                        self.clip_id, kf.tick_offset, prev
                    )));
                }
            }
            if kf.tick_offset > self.duration_ticks {
                return Err(AnimError::InvalidClip(format!(
                    "clip '{}': keyframe tick_offset {} exceeds duration_ticks {}",
                    self.clip_id, kf.tick_offset, self.duration_ticks
                )));
            }
            for &bone_idx in kf.bone_transforms.keys() {
                if usize::from(bone_idx) >= bone_count {
                    return Err(AnimError::InvalidClip(format!(
                        "clip '{}': keyframe bone index {} out of range ({} bones)",
                        self.clip_id, bone_idx, bone_count
                    )));
                }
            }
            prev_tick = Some(kf.tick_offset);
        }
        Ok(())
    }

    /// Evaluates the clip's root `(pos_um, yaw_micro_rad)` at `local_tick` clamped to `[0, duration_ticks]`.
    pub fn sample_root_at_unwrapped(&self, local_tick: u32) -> ([i64; 3], i32) {
        let t_clamped = local_tick.min(self.duration_ticks);
        let (k0, k1, alpha) = self.bracket_keyframes(t_clamped);
        let mut pos = [0_i64; 3];
        for axis in 0..3 {
            let diff = (k1.root_pos_um[axis] - k0.root_pos_um[axis]) as f32;
            let step = DetMath::round_f32(DetMath::lerp_f32(0.0, diff, alpha)) as i64;
            pos[axis] = k0.root_pos_um[axis].saturating_add(step);
        }
        let dyaw = wrap_delta_yaw_micro_rad(
            i64::from(k1.root_yaw_micro_rad) - i64::from(k0.root_yaw_micro_rad),
        );
        let yaw_step = DetMath::round_f32(DetMath::lerp_f32(0.0, dyaw as f32, alpha)) as i64;
        let yaw = wrap_delta_yaw_micro_rad(i64::from(k0.root_yaw_micro_rad) + yaw_step);
        (pos, yaw)
    }

    /// Evaluates the clip's continuous root `(pos_um, yaw_micro_rad)` at `local_tick`, accumulating
    /// full cycle displacement across loop boundaries when `self.looping` is enabled.
    pub fn sample_root_at(&self, local_tick: u32) -> ([i64; 3], i32) {
        if !self.looping || self.duration_ticks == 0 || local_tick <= self.duration_ticks {
            return self.sample_root_at_unwrapped(local_tick);
        }
        let cycles = i64::from(local_tick / self.duration_ticks);
        let rem = local_tick % self.duration_ticks;
        let (p_start, y_start) = self.sample_root_at_unwrapped(0);
        let (p_end, y_end) = self.sample_root_at_unwrapped(self.duration_ticks);
        let (p_rem, y_rem) = self.sample_root_at_unwrapped(rem);

        let cycle_dp = [
            p_end[0].saturating_sub(p_start[0]),
            p_end[1].saturating_sub(p_start[1]),
            p_end[2].saturating_sub(p_start[2]),
        ];
        let cycle_dy = i64::from(wrap_delta_yaw_micro_rad(
            i64::from(y_end) - i64::from(y_start),
        ));

        let pos = [
            p_rem[0].saturating_add(cycle_dp[0].saturating_mul(cycles)),
            p_rem[1].saturating_add(cycle_dp[1].saturating_mul(cycles)),
            p_rem[2].saturating_add(cycle_dp[2].saturating_mul(cycles)),
        ];
        let yaw = wrap_delta_yaw_micro_rad(i64::from(y_rem) + cycle_dy.saturating_mul(cycles));
        (pos, yaw)
    }

    /// Evaluates full per-bone local poses for this clip at `local_tick`.
    pub fn sample_local_pose(
        &self,
        rig: &SkeletonRig,
        local_tick: u32,
        use_slerp: bool,
    ) -> Vec<EvaluatedBonePose> {
        let t_clamped = self.normalize_tick(local_tick);
        let (k0, k1, alpha) = self.bracket_keyframes(t_clamped);
        let mut poses = Vec::with_capacity(rig.bones.len());
        for (idx, bone) in rig.bones.iter().enumerate() {
            let bone_id = idx as u16;
            let b0 = k0
                .bone_transforms
                .get(&bone_id)
                .unwrap_or(&bone.bind_local);
            let b1 = k1
                .bone_transforms
                .get(&bone_id)
                .unwrap_or(&bone.bind_local);
            let p0 = EvaluatedBonePose::from_local(b0);
            let p1 = EvaluatedBonePose::from_local(b1);
            poses.push(p0.blend_toward(&p1, alpha, use_slerp));
        }
        poses
    }

    fn normalize_tick(&self, local_tick: u32) -> u32 {
        if self.looping && self.duration_ticks > 0 {
            local_tick % self.duration_ticks
        } else {
            local_tick.min(self.duration_ticks)
        }
    }

    fn bracket_keyframes(&self, tick: u32) -> (&AnimKeyframe, &AnimKeyframe, f32) {
        if self.keyframes.len() == 1 || tick <= self.keyframes[0].tick_offset {
            let first = &self.keyframes[0];
            return (first, first, 0.0);
        }
        let last = self
            .keyframes
            .last()
            .expect("validated clip has >= 1 keyframe");
        if tick >= last.tick_offset {
            return (last, last, 0.0);
        }
        for pair in self.keyframes.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            if tick >= a.tick_offset && tick <= b.tick_offset {
                let span = b.tick_offset - a.tick_offset;
                let alpha = if span == 0 {
                    0.0
                } else {
                    DetMath::canonicalize_f32((tick - a.tick_offset) as f32 / (span as f32))
                };
                return (a, b, alpha);
            }
        }
        (last, last, 0.0)
    }
}

/// Per-bone permille mask (`0..=1000`) used for deterministic layered skeletal blending.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoneMaskSpec {
    pub name: String,
    pub default_weight_permille: u16,
    pub bone_weights_permille: BTreeMap<u16, u16>,
}

impl BoneMaskSpec {
    /// Returns the clamped mask weight in `[0.0, 1.0]` for `bone_index`.
    #[inline]
    pub fn weight_f32(&self, bone_index: u16) -> f32 {
        let permille = self
            .bone_weights_permille
            .get(&bone_index)
            .copied()
            .unwrap_or(self.default_weight_permille)
            .min(1_000);
        DetMath::canonicalize_f32(f32::from(permille) * 1e-3_f32)
    }
}

/// Single blend layer entry inside an [`AnimGraphDocument`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlendLayerSpec {
    pub layer_id: String,
    pub clip_id: String,
    pub weight_permille: u16,
    pub mask_name: Option<String>,
    pub use_slerp: bool,
}

/// Declarative `.animgraph.ron` asset describing rig, clips, masks, and layered blend graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnimGraphDocument {
    pub graph_id: String,
    pub skeleton: SkeletonRig,
    pub clips: BTreeMap<String, AnimClipSpec>,
    pub masks: BTreeMap<String, BoneMaskSpec>,
    pub layers: Vec<BlendLayerSpec>,
}

impl AnimGraphDocument {
    /// Parses and validates an `.animgraph.ron` document from RON text.
    pub fn from_ron_str(ron_text: &str) -> Result<Self, AnimError> {
        let doc: Self = ron::from_str(ron_text).map_err(|e| AnimError::Ron(e.to_string()))?;
        doc.validate()?;
        Ok(doc)
    }

    /// Validates and serializes this [`AnimGraphDocument`] to canonical pretty RON text.
    pub fn to_ron_pretty(&self) -> Result<String, AnimError> {
        self.validate()?;
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| AnimError::Ron(e.to_string()))
    }

    /// Validates rig topology, clip keyframes, masks, and blend layer references.
    pub fn validate(&self) -> Result<(), AnimError> {
        if self.graph_id.is_empty() {
            return Err(AnimError::InvalidGraph(
                "graph_id cannot be empty".to_owned(),
            ));
        }
        self.skeleton.validate()?;
        let bone_count = self.skeleton.bones.len();

        for (key, clip) in &self.clips {
            if key != &clip.clip_id {
                return Err(AnimError::InvalidClip(format!(
                    "clip map key '{key}' does not match clip_id '{}'",
                    clip.clip_id
                )));
            }
            clip.validate(bone_count)?;
        }

        for (key, mask) in &self.masks {
            if key != &mask.name {
                return Err(AnimError::InvalidGraph(format!(
                    "mask map key '{key}' does not match mask.name '{}'",
                    mask.name
                )));
            }
            if mask.default_weight_permille > 1_000 {
                return Err(AnimError::InvalidGraph(format!(
                    "mask '{}': default_weight_permille {} exceeds 1000",
                    mask.name, mask.default_weight_permille
                )));
            }
            for (&bone_idx, &w) in &mask.bone_weights_permille {
                if usize::from(bone_idx) >= bone_count {
                    return Err(AnimError::InvalidGraph(format!(
                        "mask '{}': bone index {} out of range ({} bones)",
                        mask.name, bone_idx, bone_count
                    )));
                }
                if w > 1_000 {
                    return Err(AnimError::InvalidGraph(format!(
                        "mask '{}': weight {} exceeds 1000 on bone {}",
                        mask.name, w, bone_idx
                    )));
                }
            }
        }

        for layer in &self.layers {
            if !self.clips.contains_key(&layer.clip_id) {
                return Err(AnimError::UnknownClip(layer.clip_id.clone()));
            }
            if layer.weight_permille > 1_000 {
                return Err(AnimError::InvalidGraph(format!(
                    "layer '{}': weight_permille {} exceeds 1000",
                    layer.layer_id, layer.weight_permille
                )));
            }
            if let Some(mask_name) = &layer.mask_name {
                if !self.masks.contains_key(mask_name) {
                    return Err(AnimError::UnknownMask(mask_name.clone()));
                }
            }
        }
        Ok(())
    }
}

/// Runtime playback cursor for a single layer in [`AnimGraphDocument`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerPlaybackState {
    pub layer_id: String,
    pub local_tick: u32,
    pub weight_override_permille: Option<u16>,
}

impl LayerPlaybackState {
    /// Creates a playback cursor using the layer's authored default blend weight.
    pub fn new(layer_id: impl Into<String>, local_tick: u32) -> Self {
        Self {
            layer_id: layer_id.into(),
            local_tick,
            weight_override_permille: None,
        }
    }
}

/// Evaluates a deterministic layered skeletal pose across all layers in `graph`.
///
/// Layers are applied sequentially in authored order over the skeleton's bind pose using
/// per-bone mask weights, `DetMath::lerp_f32` translation/scale interpolation, and
/// deterministic quaternion `slerp`/`nlerp` backed by `DetMath::sqrt_f32`.
pub fn evaluate_blended_pose(
    graph: &AnimGraphDocument,
    layer_states: &[LayerPlaybackState],
) -> Result<EvaluatedSkeletonPose, AnimError> {
    graph.validate()?;

    let mut state_by_layer: BTreeMap<&str, &LayerPlaybackState> = BTreeMap::new();
    for st in layer_states {
        state_by_layer.insert(st.layer_id.as_str(), st);
    }

    let mut accum: Vec<EvaluatedBonePose> = graph
        .skeleton
        .bones
        .iter()
        .map(|bone| EvaluatedBonePose::from_local(&bone.bind_local))
        .collect();

    for layer in &graph.layers {
        let clip = graph
            .clips
            .get(&layer.clip_id)
            .ok_or_else(|| AnimError::UnknownClip(layer.clip_id.clone()))?;
        let playback = state_by_layer.get(layer.layer_id.as_str()).copied();
        let local_tick = playback.map_or(0, |p| p.local_tick);
        let weight_permille = playback
            .and_then(|p| p.weight_override_permille)
            .unwrap_or(layer.weight_permille)
            .min(1_000);
        if weight_permille == 0 {
            continue;
        }
        let layer_weight = DetMath::canonicalize_f32(f32::from(weight_permille) * 1e-3_f32);
        let mask = match &layer.mask_name {
            Some(name) => Some(
                graph
                    .masks
                    .get(name)
                    .ok_or_else(|| AnimError::UnknownMask(name.clone()))?,
            ),
            None => None,
        };

        let sampled = clip.sample_local_pose(&graph.skeleton, local_tick, layer.use_slerp);
        for (idx, dst) in accum.iter_mut().enumerate() {
            let mask_w = mask.map_or(1.0_f32, |m| m.weight_f32(idx as u16));
            let effective_w = DetMath::canonicalize_f32(layer_weight * mask_w);
            if effective_w > 0.0 {
                *dst = dst.blend_toward(&sampled[idx], effective_w, layer.use_slerp);
            }
        }
    }

    Ok(EvaluatedSkeletonPose::from_local_poses(
        &graph.skeleton,
        accum,
    ))
}

/// Extracts an authoritative [`DeterministicRootMotionStep`] between `prev_local_tick` and
/// `curr_local_tick` of `clip` (handling looping wraparound cleanly).
pub fn extract_root_motion_step(
    clip: &AnimClipSpec,
    tick: Tick,
    prev_local_tick: u32,
    curr_local_tick: u32,
) -> Result<DeterministicRootMotionStep, AnimError> {
    if clip.keyframes.is_empty() || clip.duration_ticks == 0 {
        return Err(AnimError::InvalidClip(format!(
            "clip '{}' has no keyframes or zero duration",
            clip.clip_id
        )));
    }

    if clip.looping && curr_local_tick < prev_local_tick {
        // Split across the loop boundary [prev -> duration] + [0 -> curr].
        let (p_prev, y_prev) = clip.sample_root_at_unwrapped(prev_local_tick);
        let (p_end, y_end) = clip.sample_root_at_unwrapped(clip.duration_ticks);
        let (p_start, y_start) = clip.sample_root_at_unwrapped(0);
        let (p_curr, y_curr) = clip.sample_root_at_unwrapped(curr_local_tick);

        let delta_pos_um = [
            (p_end[0] - p_prev[0]).saturating_add(p_curr[0] - p_start[0]),
            (p_end[1] - p_prev[1]).saturating_add(p_curr[1] - p_start[1]),
            (p_end[2] - p_prev[2]).saturating_add(p_curr[2] - p_start[2]),
        ];
        let dy1 = wrap_delta_yaw_micro_rad(i64::from(y_end) - i64::from(y_prev));
        let dy2 = wrap_delta_yaw_micro_rad(i64::from(y_curr) - i64::from(y_start));
        let delta_yaw_micro_rad = wrap_delta_yaw_micro_rad(i64::from(dy1) + i64::from(dy2));
        return Ok(DeterministicRootMotionStep {
            tick,
            delta_pos_um,
            delta_yaw_micro_rad,
        });
    }

    let (p_prev, y_prev) = clip.sample_root_at_unwrapped(prev_local_tick);
    let (p_curr, y_curr) = clip.sample_root_at_unwrapped(curr_local_tick);
    let delta_pos_um = [
        p_curr[0].saturating_sub(p_prev[0]),
        p_curr[1].saturating_sub(p_prev[1]),
        p_curr[2].saturating_sub(p_prev[2]),
    ];
    let delta_yaw_micro_rad = wrap_delta_yaw_micro_rad(i64::from(y_curr) - i64::from(y_prev));

    Ok(DeterministicRootMotionStep {
        tick,
        delta_pos_um,
        delta_yaw_micro_rad,
    })
}

#[inline]
pub(crate) const fn wrap_delta_yaw_micro_rad(raw: i64) -> i32 {
    let mut y = raw % TAU_MICRO_RAD;
    if y > PI_MICRO_RAD {
        y -= TAU_MICRO_RAD;
    } else if y <= -PI_MICRO_RAD {
        y += TAU_MICRO_RAD;
    }
    y as i32
}
