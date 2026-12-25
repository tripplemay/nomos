#![forbid(unsafe_code)]
//! `nomos_anim` — Deterministic CPU Skeletal Animation & Motion Matching Contract.
//!
//! Runtime skeletal pose evaluation runs deterministically on CPU (`ozz-animation-rs` +
//! `.animgraph.ron` Motion Matching); secondary Spring-Bone chains execute strictly in
//! `PresentationWorld`. Facial animation targets the standard 52-blendshape rig (`Audio2Face-3D v3`).

pub mod graph;
pub mod motion_matching;
pub mod rig;
pub mod spring_bone;

use nomos_core::{Tick, WorldPos};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use graph::{
    evaluate_blended_pose, extract_root_motion_step, AnimClipSpec, AnimGraphDocument, AnimKeyframe,
    BlendLayerSpec, BoneMaskSpec, LayerPlaybackState,
};
pub use motion_matching::{
    MotionMatchResult, MotionMatchWeights, MotionMatchingDatabase, MotionPoseFeature,
};
pub use rig::{
    BoneLocalTransform, BoneSpec, DetQuat, EvaluatedBonePose, EvaluatedSkeletonPose, SkeletonRig,
};
pub use spring_bone::{SpringBoneChain, SpringBoneConfig};

/// Standard ARKit / Audio2Face-3D v3.0 facial blendshape channel count.
pub const FACIAL_BLENDSHAPE_COUNT: usize = 52;

/// Authoritative root-motion displacement extracted on a deterministic [`Tick`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicRootMotionStep {
    pub tick: Tick,
    pub delta_pos_um: [i64; 3],
    pub delta_yaw_micro_rad: i32,
}

/// Declarative `.animgraph.ron` Motion Matching trajectory query sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryQueryPoint {
    pub future_offset_ticks: u32,
    pub target_pos: WorldPos,
    pub facing_yaw_micro_rad: i32,
}

/// Quantized 52-channel facial blendshape frame (`0..=1000` permille weights).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacialBlendshapeFrame {
    pub tick: Tick,
    pub weights_permille: Vec<u16>,
}

impl FacialBlendshapeFrame {
    /// Creates a neutral 52-channel blendshape frame.
    pub fn neutral(tick: Tick) -> Self {
        Self {
            tick,
            weights_permille: vec![0; FACIAL_BLENDSHAPE_COUNT],
        }
    }

    /// Deterministically mixes `self` toward `other` by `weight_permille` (`0..=1000`)
    /// across all 52 ARKit / Audio2Face channels using exact rounded integer arithmetic.
    pub fn blend(&self, other: &Self, weight_permille: u16) -> Self {
        let w = u32::from(weight_permille.min(1_000));
        let inv_w = 1_000_u32 - w;
        let mut weights = Vec::with_capacity(FACIAL_BLENDSHAPE_COUNT);
        for idx in 0..FACIAL_BLENDSHAPE_COUNT {
            let a = u32::from(self.weights_permille.get(idx).copied().unwrap_or(0).min(1_000));
            let b = u32::from(other.weights_permille.get(idx).copied().unwrap_or(0).min(1_000));
            let mixed = ((a * inv_w + b * w + 500) / 1_000).min(1_000) as u16;
            weights.push(mixed);
        }
        Self {
            tick: self.tick.max(other.tick),
            weights_permille: weights,
        }
    }

    /// Applies an additive facial expression channel overlay scaled by `weight_permille`, clamped to `1000`.
    pub fn additive_layer(&self, additive: &Self, weight_permille: u16) -> Self {
        let w = u32::from(weight_permille.min(1_000));
        let mut weights = Vec::with_capacity(FACIAL_BLENDSHAPE_COUNT);
        for idx in 0..FACIAL_BLENDSHAPE_COUNT {
            let base = u32::from(self.weights_permille.get(idx).copied().unwrap_or(0).min(1_000));
            let add = u32::from(additive.weights_permille.get(idx).copied().unwrap_or(0).min(1_000));
            let combined = (base + (add * w + 500) / 1_000).min(1_000) as u16;
            weights.push(combined);
        }
        Self {
            tick: self.tick.max(additive.tick),
            weights_permille: weights,
        }
    }

    /// Computes a deterministic BLAKE3 digest of this 52-channel facial frame.
    pub fn blake3_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_FACIAL_52_V1");
        hasher.update(&self.tick.0.to_le_bytes());
        for idx in 0..FACIAL_BLENDSHAPE_COUNT {
            let w = self.weights_permille.get(idx).copied().unwrap_or(0).min(1_000);
            hasher.update(&w.to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }
}

/// Errors produced during `.animgraph.ron` validation, blending, or spring-bone initialization.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AnimError {
    #[error("invalid skeleton rig: {0}")]
    InvalidSkeleton(String),
    #[error("invalid animation clip: {0}")]
    InvalidClip(String),
    #[error("invalid animation graph: {0}")]
    InvalidGraph(String),
    #[error("unknown animation clip '{0}'")]
    UnknownClip(String),
    #[error("unknown bone mask '{0}'")]
    UnknownMask(String),
    #[error("invalid spring bone chain: {0}")]
    InvalidSpringChain(String),
    #[error("RON parse/serialize error: {0}")]
    Ron(String),
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use nomos_core::{math::DetMath, MICROMETERS_PER_METER};

    use super::*;

    fn sample_anim_graph() -> AnimGraphDocument {
        let skeleton = SkeletonRig {
            name: "scout_humanoid".to_owned(),
            bones: vec![
                BoneSpec {
                    name: "root".to_owned(),
                    parent: None,
                    bind_local: BoneLocalTransform::IDENTITY,
                },
                BoneSpec {
                    name: "spine".to_owned(),
                    parent: Some(0),
                    bind_local: BoneLocalTransform {
                        translation_um: [0, 1_000_000, 0],
                        euler_micro_rad: [0, 0, 0],
                        scale_permille: [1_000, 1_000, 1_000],
                    },
                },
                BoneSpec {
                    name: "right_arm".to_owned(),
                    parent: Some(1),
                    bind_local: BoneLocalTransform {
                        translation_um: [350_000, 400_000, 0],
                        euler_micro_rad: [0, 0, 0],
                        scale_permille: [1_000, 1_000, 1_000],
                    },
                },
            ],
        };

        // Clip 1: crouched stealth walk along -Z
        let mut walk_kf0_bones = BTreeMap::new();
        walk_kf0_bones.insert(
            1,
            BoneLocalTransform {
                translation_um: [0, 800_000, 0],
                euler_micro_rad: [0, -100_000, 0],
                scale_permille: [1_000, 1_000, 1_000],
            },
        );
        let mut walk_kf30_bones = BTreeMap::new();
        walk_kf30_bones.insert(
            1,
            BoneLocalTransform {
                translation_um: [0, 840_000, 0],
                euler_micro_rad: [0, -140_000, 0],
                scale_permille: [1_000, 1_000, 1_000],
            },
        );
        let walk_clip = AnimClipSpec {
            clip_id: "stealth_walk_fwd".to_owned(),
            sample_rate_hz: 60,
            duration_ticks: 30,
            looping: true,
            keyframes: vec![
                AnimKeyframe {
                    tick_offset: 0,
                    bone_transforms: walk_kf0_bones,
                    root_pos_um: [0, 0, 0],
                    root_yaw_micro_rad: 0,
                },
                AnimKeyframe {
                    tick_offset: 30,
                    bone_transforms: walk_kf30_bones,
                    root_pos_um: [0, 0, -1_500_000],
                    root_yaw_micro_rad: 0,
                },
            ],
        };

        // Clip 2: upper-body rifle aim overlay targeting right_arm (bone 2)
        let mut aim_kf0_bones = BTreeMap::new();
        aim_kf0_bones.insert(
            2,
            BoneLocalTransform {
                translation_um: [350_000, 450_000, -150_000],
                euler_micro_rad: [0, 1_570_796, 0],
                scale_permille: [1_000, 1_000, 1_000],
            },
        );
        let aim_clip = AnimClipSpec {
            clip_id: "aim_rifle_upper".to_owned(),
            sample_rate_hz: 60,
            duration_ticks: 20,
            looping: false,
            keyframes: vec![AnimKeyframe {
                tick_offset: 0,
                bone_transforms: aim_kf0_bones,
                root_pos_um: [0, 0, 0],
                root_yaw_micro_rad: 0,
            }],
        };

        let mut clips = BTreeMap::new();
        clips.insert(walk_clip.clip_id.clone(), walk_clip);
        clips.insert(aim_clip.clip_id.clone(), aim_clip);

        let mut upper_weights = BTreeMap::new();
        upper_weights.insert(0, 0);
        upper_weights.insert(1, 0);
        upper_weights.insert(2, 1_000);
        let mut masks = BTreeMap::new();
        masks.insert(
            "right_arm_only".to_owned(),
            BoneMaskSpec {
                name: "right_arm_only".to_owned(),
                default_weight_permille: 0,
                bone_weights_permille: upper_weights,
            },
        );

        AnimGraphDocument {
            graph_id: "qinghe_scout_locomotion".to_owned(),
            skeleton,
            clips,
            masks,
            layers: vec![
                BlendLayerSpec {
                    layer_id: "base_locomotion".to_owned(),
                    clip_id: "stealth_walk_fwd".to_owned(),
                    weight_permille: 1_000,
                    mask_name: None,
                    use_slerp: true,
                },
                BlendLayerSpec {
                    layer_id: "upper_aim".to_owned(),
                    clip_id: "aim_rifle_upper".to_owned(),
                    weight_permille: 500,
                    mask_name: Some("right_arm_only".to_owned()),
                    use_slerp: false,
                },
            ],
        }
    }

    #[test]
    fn animgraph_ron_roundtrip_and_validation() {
        let doc = sample_anim_graph();
        let ron_text = doc.to_ron_pretty().expect("serialize animgraph");
        let parsed = AnimGraphDocument::from_ron_str(&ron_text).expect("parse animgraph");
        assert_eq!(parsed, doc);

        // Broken parent hierarchy (parent >= self_idx) must be rejected.
        let mut bad = doc;
        bad.skeleton.bones[1].parent = Some(2);
        assert!(matches!(bad.validate(), Err(AnimError::InvalidSkeleton(_))));
    }

    #[test]
    fn layered_pose_blending_and_root_motion_determinism() {
        let doc = sample_anim_graph();
        let states = vec![
            LayerPlaybackState::new("base_locomotion", 15),
            LayerPlaybackState::new("upper_aim", 0),
        ];

        let pose_a = evaluate_blended_pose(&doc, &states).expect("eval pose A");
        let pose_b = evaluate_blended_pose(&doc, &states).expect("eval pose B");
        assert_eq!(pose_a, pose_b);
        assert_eq!(pose_a.blake3_digest(), pose_b.blake3_digest());

        // Bone 1 (spine) must reflect base locomotion midpoint (820_000 μm) unaffected by right_arm mask.
        assert_eq!(pose_a.local_bones[1].translation_um[1], 820_000);
        // Bone 2 (right_arm) must reflect 50% blend toward aim layer (z = -75_000 μm, y = 425_000 μm).
        assert_eq!(pose_a.local_bones[2].translation_um[1], 425_000);
        assert_eq!(pose_a.local_bones[2].translation_um[2], -75_000);
        // Unit quaternion norm check on all evaluated bones.
        for bone in &pose_a.local_bones {
            let norm = DetMath::sqrt_f32(bone.rotation.dot(bone.rotation));
            assert!((norm - 1.0).abs() < 1e-5);
        }

        // Root motion extraction: 10 ticks of a 30-tick -1.5m clip moves exactly -0.5m along -Z!
        let walk = &doc.clips["stealth_walk_fwd"];
        let step = extract_root_motion_step(walk, Tick(42), 5, 15).expect("extract root motion");
        assert_eq!(step.tick, Tick(42));
        assert_eq!(step.delta_pos_um, [0, 0, -500_000]);
        assert_eq!(step.delta_yaw_micro_rad, 0);

        // Looping wraparound across tick 25 -> 5 covers 10 ticks -> also -500_000 μm!
        let wrapped = extract_root_motion_step(walk, Tick(43), 25, 5).expect("wrapped step");
        assert_eq!(wrapped.delta_pos_um, [0, 0, -500_000]);
    }

    #[test]
    fn motion_matching_selects_optimal_clip_with_lexicographic_tie_break() {
        let m = MICROMETERS_PER_METER;
        let mut db = MotionMatchingDatabase::new(MotionMatchWeights::default());

        db.add_feature(MotionPoseFeature {
            clip_id: "idle_breathe".to_owned(),
            frame_index: 0,
            velocity_um_per_s: [0, 0, 0],
            future_trajectory: vec![
                TrajectoryQueryPoint {
                    future_offset_ticks: 15,
                    target_pos: WorldPos::ZERO,
                    facing_yaw_micro_rad: 0,
                },
                TrajectoryQueryPoint {
                    future_offset_ticks: 30,
                    target_pos: WorldPos::ZERO,
                    facing_yaw_micro_rad: 0,
                },
            ],
        });
        db.add_feature(MotionPoseFeature {
            clip_id: "sprint_north".to_owned(),
            frame_index: 12,
            velocity_um_per_s: [0, 0, -4 * m],
            future_trajectory: vec![
                TrajectoryQueryPoint {
                    future_offset_ticks: 15,
                    target_pos: WorldPos::from_micrometers(0, 0, -m),
                    facing_yaw_micro_rad: 0,
                },
                TrajectoryQueryPoint {
                    future_offset_ticks: 30,
                    target_pos: WorldPos::from_micrometers(0, 0, -2 * m),
                    facing_yaw_micro_rad: 0,
                },
            ],
        });
        db.add_feature(MotionPoseFeature {
            clip_id: "strafe_west".to_owned(),
            frame_index: 4,
            velocity_um_per_s: [-2 * m, 0, 0],
            future_trajectory: vec![
                TrajectoryQueryPoint {
                    future_offset_ticks: 15,
                    target_pos: WorldPos::from_micrometers(-500_000, 0, 0),
                    facing_yaw_micro_rad: 1_570_796,
                },
                TrajectoryQueryPoint {
                    future_offset_ticks: 30,
                    target_pos: WorldPos::from_micrometers(-m, 0, 0),
                    facing_yaw_micro_rad: 1_570_796,
                },
            ],
        });

        let query = [
            TrajectoryQueryPoint {
                future_offset_ticks: 15,
                target_pos: WorldPos::from_micrometers(0, 0, -950_000),
                facing_yaw_micro_rad: 0,
            },
            TrajectoryQueryPoint {
                future_offset_ticks: 30,
                target_pos: WorldPos::from_micrometers(0, 0, -1_950_000),
                facing_yaw_micro_rad: 0,
            },
        ];
        let best = db
            .query_best_frame(&query, [0, 0, -3_900_000])
            .expect("match found");
        assert_eq!(best.clip_id, "sprint_north");
        assert_eq!(best.frame_index, 12);

        // Lexicographic tie-break check when two clips have identical feature cost.
        let mut tie_db = MotionMatchingDatabase::new(MotionMatchWeights::default());
        tie_db.add_feature(MotionPoseFeature {
            clip_id: "clip_b".to_owned(),
            frame_index: 5,
            velocity_um_per_s: [0, 0, 0],
            future_trajectory: vec![],
        });
        tie_db.add_feature(MotionPoseFeature {
            clip_id: "clip_a".to_owned(),
            frame_index: 9,
            velocity_um_per_s: [0, 0, 0],
            future_trajectory: vec![],
        });
        tie_db.add_feature(MotionPoseFeature {
            clip_id: "clip_a".to_owned(),
            frame_index: 2,
            velocity_um_per_s: [0, 0, 0],
            future_trajectory: vec![],
        });
        let tie_best = tie_db.query_best_frame(&[], [0, 0, 0]).expect("tie match");
        assert_eq!(tie_best.clip_id, "clip_a");
        assert_eq!(tie_best.frame_index, 2);
        assert_eq!(tie_best.cost, 0);
    }

    #[test]
    fn facial_52_blendshape_mixing_is_exact_and_clamped() {
        let mut frame_a = FacialBlendshapeFrame::neutral(Tick(10));
        let mut frame_b = FacialBlendshapeFrame::neutral(Tick(12));
        frame_a.weights_permille[0] = 200; // eyeBlinkLeft
        frame_a.weights_permille[24] = 800; // jawOpen
        frame_b.weights_permille[0] = 1_000;
        frame_b.weights_permille[24] = 0;
        frame_b.weights_permille[51] = 600; // tongueOut

        let half = frame_a.blend(&frame_b, 500);
        assert_eq!(half.weights_permille.len(), FACIAL_BLENDSHAPE_COUNT);
        assert_eq!(half.tick, Tick(12));
        assert_eq!(half.weights_permille[0], 600);
        assert_eq!(half.weights_permille[24], 400);
        assert_eq!(half.weights_permille[51], 300);

        let full_b = frame_a.blend(&frame_b, 1_500); // clamped to 1000
        assert_eq!(full_b.weights_permille, frame_b.weights_permille);
        assert_eq!(half.blake3_digest(), frame_a.blend(&frame_b, 500).blake3_digest());
    }

    #[test]
    fn presentation_spring_bone_chain_preserves_lengths_and_settles_after_impulse() {
        let m = MICROMETERS_PER_METER;
        let anchor_start = WorldPos::from_micrometers(5_000 * m, 2 * m, -5_000 * m);
        let cfg = SpringBoneConfig {
            segment_lengths_um: vec![200_000, 200_000, 200_000],
            stiffness: 0.15,
            damping: 0.20,
            gravity_m_s2: [0.0, -9.81, 0.0],
            rest_direction: [0.0, -1.0, 0.0],
            constraint_iterations: 6,
        };
        let mut chain = SpringBoneChain::new(anchor_start, cfg).expect("init spring chain");

        // Dash anchor rapidly forward (-Z) for 10 frames so chain trails behind with inertial lag.
        let mut anchor = anchor_start;
        for _ in 0..10 {
            anchor = anchor.saturating_translate(glam::I64Vec3::new(0, 0, -100_000));
            chain.step(anchor, 1.0 / 60.0);
        }
        let peak_energy = chain.motion_energy_sq();
        assert!(peak_energy > 1e-4, "expected active motion after dash, got {peak_energy}");
        // Tail should lag behind (+Z relative to anchor moved along -Z).
        assert!(chain.anchor_relative_offsets_m()[3][2] > 0.05);

        // Hold anchor stationary for 180 frames (3 seconds) -> damped Verlet must settle smoothly.
        for _ in 0..180 {
            chain.step(anchor, 1.0 / 60.0);
        }
        let settled_energy = chain.motion_energy_sq();
        assert!(
            settled_energy < 1e-7,
            "expected spring chain to settle, got energy={settled_energy}"
        );

        // Verify all segment lengths remain preserved within 1mm after settling.
        let offsets = chain.anchor_relative_offsets_m();
        for seg in offsets.windows(2) {
            let dx = seg[1][0] - seg[0][0];
            let dy = seg[1][1] - seg[0][1];
            let dz = seg[1][2] - seg[0][2];
            let len = DetMath::sqrt_f32(dx * dx + dy * dy + dz * dz);
            assert!((len - 0.20_f32).abs() < 1e-3, "segment drifted to {len} m");
        }
        // World positions stay anchored accurately at 5,000m LWC offset.
        let world_nodes = chain.node_world_positions();
        assert_eq!(world_nodes[0], anchor);
    }

    #[test]
    fn det_quat_matches_right_handed_cardinal_conventions_and_graph_bakes_motion_db() {
        // +pi/2 yaw rotates forward (-Z) to West (-X), matching nomos_core & nomos_world_ir.
        let q_west = DetQuat::from_euler_micro_rad(1_570_796, 0, 0);
        let fwd_west = q_west.rotate_vec3([0.0, 0.0, -1.0]);
        assert!((fwd_west[0] - (-1.0)).abs() < 1e-5);
        assert!(fwd_west[1].abs() < 1e-5);
        assert!(fwd_west[2].abs() < 1e-5);

        // +pi/2 pitch rotates forward (-Z) to Up (+Y).
        let q_up = DetQuat::from_euler_micro_rad(0, 1_570_796, 0);
        let fwd_up = q_up.rotate_vec3([0.0, 0.0, -1.0]);
        assert!(fwd_up[0].abs() < 1e-5);
        assert!((fwd_up[1] - 1.0).abs() < 1e-5);
        assert!(fwd_up[2].abs() < 1e-5);

        // MotionMatchingDatabase baked directly from AnimGraphDocument queries looping walk clip cleanly.
        let doc = sample_anim_graph();
        let db = MotionMatchingDatabase::from_anim_graph(&doc, &[10, 20], MotionMatchWeights::default());
        assert_eq!(db.len(), 50); // 30 walk frames + 20 aim frames
        let walk_query = [
            TrajectoryQueryPoint {
                future_offset_ticks: 10,
                target_pos: WorldPos::from_micrometers(0, 0, -500_000),
                facing_yaw_micro_rad: 0,
            },
            TrajectoryQueryPoint {
                future_offset_ticks: 20,
                target_pos: WorldPos::from_micrometers(0, 0, -1_000_000),
                facing_yaw_micro_rad: 0,
            },
        ];
        let matched = db
            .query_best_frame(&walk_query, [0, 0, -3_000_000])
            .expect("matched walk frame");
        assert_eq!(matched.clip_id, "stealth_walk_fwd");
        assert_eq!(matched.cost, 0);
    }
}
