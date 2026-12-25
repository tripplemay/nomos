//! Deterministic skeleton rig hierarchy, micrometer bone transforms, and software-`libm` quaternions.

use std::collections::BTreeSet;

use nomos_core::math::DetMath;
use serde::{Deserialize, Serialize};

use crate::AnimError;

/// Deterministic unit quaternion `[x, y, z, w]` backed strictly by `DetMath` (`libm`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetQuat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for DetQuat {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl DetQuat {
    /// Identity rotation `(0, 0, 0, 1)`.
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// Constructs a canonicalized quaternion from raw components.
    #[inline]
    pub fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self {
            x: DetMath::canonicalize_f32(x),
            y: DetMath::canonicalize_f32(y),
            z: DetMath::canonicalize_f32(z),
            w: DetMath::canonicalize_f32(w),
        }
    }

    /// Builds a unit quaternion from deterministic microradian Euler angles
    /// `(yaw_y, pitch_x, roll_z)` in Right-Handed `+Y` Up, `-Z` Forward convention (`q_y * q_x * q_z`).
    pub fn from_euler_micro_rad(
        yaw_micro_rad: i32,
        pitch_micro_rad: i32,
        roll_micro_rad: i32,
    ) -> Self {
        let half_y = (yaw_micro_rad as f32) * 0.5e-6_f32;
        let half_p = (pitch_micro_rad as f32) * 0.5e-6_f32;
        let half_r = (roll_micro_rad as f32) * 0.5e-6_f32;

        let (sy, cy) = DetMath::sin_cos_f32(half_y);
        let (sp, cp) = DetMath::sin_cos_f32(half_p);
        let (sr, cr) = DetMath::sin_cos_f32(half_r);

        let qy = Self::from_xyzw(0.0, sy, 0.0, cy);
        let qx = Self::from_xyzw(sp, 0.0, 0.0, cp);
        let qz = Self::from_xyzw(0.0, 0.0, sr, cr);
        (qy * qx * qz).normalize()
    }

    /// Quaternion dot product.
    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        DetMath::canonicalize_f32(
            self.x * other.x + self.y * other.y + self.z * other.z + self.w * other.w,
        )
    }

    /// Normalizes this quaternion using software `DetMath::sqrt_f32` (returns identity if degenerate).
    pub fn normalize(self) -> Self {
        let len_sq = self.dot(self);
        let len = DetMath::sqrt_f32(len_sq);
        if len <= 1e-7_f32 || !len.is_finite() {
            return Self::IDENTITY;
        }
        let inv = 1.0_f32 / len;
        Self::from_xyzw(self.x * inv, self.y * inv, self.z * inv, self.w * inv)
    }

    /// Hamilton product `self * rhs`.
    pub fn compose(self, rhs: Self) -> Self {
        Self::from_xyzw(
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        )
    }

    /// Rotates a 3D vector `[x, y, z]` by this unit quaternion.
    pub fn rotate_vec3(self, v: [f32; 3]) -> [f32; 3] {
        let tx = 2.0_f32 * (self.y * v[2] - self.z * v[1]);
        let ty = 2.0_f32 * (self.z * v[0] - self.x * v[2]);
        let tz = 2.0_f32 * (self.x * v[1] - self.y * v[0]);

        let cx = self.y * tz - self.z * ty;
        let cy = self.z * tx - self.x * tz;
        let cz = self.x * ty - self.y * tx;

        [
            DetMath::canonicalize_f32(v[0] + self.w * tx + cx),
            DetMath::canonicalize_f32(v[1] + self.w * ty + cy),
            DetMath::canonicalize_f32(v[2] + self.w * tz + cz),
        ]
    }

    /// Deterministic shortest-arc normalized linear interpolation (NLERP) using `DetMath::lerp_f32`
    /// and `DetMath::sqrt_f32`.
    pub fn nlerp(a: Self, b: Self, t: f32) -> Self {
        let clamped_t = t.clamp(0.0, 1.0);
        let b_hemi = if a.dot(b) < 0.0 {
            Self::from_xyzw(-b.x, -b.y, -b.z, -b.w)
        } else {
            b
        };
        Self::from_xyzw(
            DetMath::lerp_f32(a.x, b_hemi.x, clamped_t),
            DetMath::lerp_f32(a.y, b_hemi.y, clamped_t),
            DetMath::lerp_f32(a.z, b_hemi.z, clamped_t),
            DetMath::lerp_f32(a.w, b_hemi.w, clamped_t),
        )
        .normalize()
    }

    /// Deterministic shortest-arc spherical linear interpolation (SLERP) using software `libm`
    /// (`DetMath::acos_f32`, `DetMath::sin_f32`, `DetMath::sqrt_f32`), falling back to [`Self::nlerp`]
    /// for nearly parallel rotations.
    pub fn slerp(a: Self, b: Self, t: f32) -> Self {
        let clamped_t = t.clamp(0.0, 1.0);
        let mut dot = a.dot(b);
        let b_hemi = if dot < 0.0 {
            dot = -dot;
            Self::from_xyzw(-b.x, -b.y, -b.z, -b.w)
        } else {
            b
        };
        if dot > 0.9995_f32 {
            return Self::nlerp(a, b_hemi, clamped_t);
        }
        let theta = DetMath::acos_f32(dot.clamp(-1.0, 1.0));
        let sin_theta = DetMath::sin_f32(theta);
        if sin_theta.abs() <= 1e-6_f32 {
            return Self::nlerp(a, b_hemi, clamped_t);
        }
        let w0 = DetMath::sin_f32((1.0_f32 - clamped_t) * theta) / sin_theta;
        let w1 = DetMath::sin_f32(clamped_t * theta) / sin_theta;
        Self::from_xyzw(
            w0 * a.x + w1 * b_hemi.x,
            w0 * a.y + w1 * b_hemi.y,
            w0 * a.z + w1 * b_hemi.z,
            w0 * a.w + w1 * b_hemi.w,
        )
        .normalize()
    }
}

impl core::ops::Mul for DetQuat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        self.compose(rhs)
    }
}

/// Authoritative integer local bone transform stored in `.animgraph.ron` (zero raw quaternions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoneLocalTransform {
    /// Local translation relative to parent bone in signed micrometers (`1 unit = 1 μm`).
    pub translation_um: [i64; 3],
    /// Local orientation as `[yaw_y, pitch_x, roll_z]` in microradians.
    pub euler_micro_rad: [i32; 3],
    /// Local non-uniform scale in permille (`1000 = 1.0x`).
    pub scale_permille: [u16; 3],
}

impl Default for BoneLocalTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl BoneLocalTransform {
    /// Identity local bone transform at zero offset, zero rotation, and `1.0x` scale.
    pub const IDENTITY: Self = Self {
        translation_um: [0, 0, 0],
        euler_micro_rad: [0, 0, 0],
        scale_permille: [1_000, 1_000, 1_000],
    };

    /// Converts integer microradian Euler angles into a deterministic [`DetQuat`].
    #[inline]
    pub fn rotation_quat(&self) -> DetQuat {
        DetQuat::from_euler_micro_rad(
            self.euler_micro_rad[0],
            self.euler_micro_rad[1],
            self.euler_micro_rad[2],
        )
    }

    /// Converts permille scale into canonicalized `f32` scale factors.
    #[inline]
    pub fn scale_f32(&self) -> [f32; 3] {
        [
            DetMath::canonicalize_f32(f32::from(self.scale_permille[0]) * 1e-3_f32),
            DetMath::canonicalize_f32(f32::from(self.scale_permille[1]) * 1e-3_f32),
            DetMath::canonicalize_f32(f32::from(self.scale_permille[2]) * 1e-3_f32),
        ]
    }
}

/// Single bone definition inside a [`SkeletonRig`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoneSpec {
    pub name: String,
    /// Parent bone index; MUST strictly precede this bone's own index (topological parent-first order).
    pub parent: Option<u16>,
    pub bind_local: BoneLocalTransform,
}

/// Topologically ordered skeletal rig authored in `.animgraph.ron`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkeletonRig {
    pub name: String,
    pub bones: Vec<BoneSpec>,
}

impl SkeletonRig {
    /// Validates bone uniqueness, non-empty rig, and strict acyclic parent-before-child ordering.
    pub fn validate(&self) -> Result<(), AnimError> {
        if self.bones.is_empty() {
            return Err(AnimError::InvalidSkeleton(
                "skeleton must contain at least one bone".to_owned(),
            ));
        }
        let mut names = BTreeSet::new();
        for (idx, bone) in self.bones.iter().enumerate() {
            if bone.name.is_empty() {
                return Err(AnimError::InvalidSkeleton(format!(
                    "bone index {idx} has empty name"
                )));
            }
            if !names.insert(bone.name.as_str()) {
                return Err(AnimError::InvalidSkeleton(format!(
                    "duplicate bone name '{}'",
                    bone.name
                )));
            }
            if let Some(parent_idx) = bone.parent {
                if usize::from(parent_idx) >= idx {
                    return Err(AnimError::InvalidSkeleton(format!(
                        "bone '{}' (index {idx}) has non-preceding parent index {parent_idx}",
                        bone.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Looks up a bone index by name.
    pub fn bone_index(&self, name: &str) -> Option<u16> {
        self.bones
            .iter()
            .position(|b| b.name == name)
            .and_then(|idx| u16::try_from(idx).ok())
    }
}

/// Evaluated local-space transform for a single bone after deterministic blending.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvaluatedBonePose {
    pub translation_um: [i64; 3],
    pub rotation: DetQuat,
    pub scale: [f32; 3],
}

impl EvaluatedBonePose {
    /// Converts a [`BoneLocalTransform`] directly into an [`EvaluatedBonePose`].
    pub fn from_local(local: &BoneLocalTransform) -> Self {
        Self {
            translation_um: local.translation_um,
            rotation: local.rotation_quat(),
            scale: local.scale_f32(),
        }
    }

    /// Blends `self` toward `target` by `weight` in `[0.0, 1.0]` using `DetMath::lerp_f32`
    /// and deterministic `slerp` or `nlerp`.
    pub fn blend_toward(&self, target: &Self, weight: f32, use_slerp: bool) -> Self {
        let t = weight.clamp(0.0, 1.0);
        if t <= 0.0 {
            return *self;
        }
        if t >= 1.0 {
            return *target;
        }
        let mut translation_um = [0_i64; 3];
        for axis in 0..3 {
            let delta = (target.translation_um[axis] - self.translation_um[axis]) as f32;
            let blended = DetMath::lerp_f32(0.0, delta, t);
            let step = DetMath::round_f32(blended) as i64;
            translation_um[axis] = self.translation_um[axis].saturating_add(step);
        }
        let rotation = if use_slerp {
            DetQuat::slerp(self.rotation, target.rotation, t)
        } else {
            DetQuat::nlerp(self.rotation, target.rotation, t)
        };
        let scale = [
            DetMath::lerp_f32(self.scale[0], target.scale[0], t),
            DetMath::lerp_f32(self.scale[1], target.scale[1], t),
            DetMath::lerp_f32(self.scale[2], target.scale[2], t),
        ];
        Self {
            translation_um,
            rotation,
            scale,
        }
    }
}

/// Complete evaluated skeleton pose in both local bone space and forward-kinematics model space.
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluatedSkeletonPose {
    pub local_bones: Vec<EvaluatedBonePose>,
    pub model_positions_um: Vec<[i64; 3]>,
    pub model_rotations: Vec<DetQuat>,
}

impl EvaluatedSkeletonPose {
    /// Runs deterministic forward kinematics over `rig` from `local_bones`.
    pub fn from_local_poses(rig: &SkeletonRig, local_bones: Vec<EvaluatedBonePose>) -> Self {
        let count = rig.bones.len();
        let mut model_positions_um: Vec<[i64; 3]> = Vec::with_capacity(count);
        let mut model_rotations: Vec<DetQuat> = Vec::with_capacity(count);

        for (idx, bone) in rig.bones.iter().enumerate() {
            let local = local_bones[idx];
            if let Some(parent_idx) = bone.parent {
                let p_idx = usize::from(parent_idx);
                let p_pos = model_positions_um[p_idx];
                let p_rot = model_rotations[p_idx];

                let offset_m = [
                    DetMath::canonicalize_f32((local.translation_um[0] as f32) * 1e-6_f32),
                    DetMath::canonicalize_f32((local.translation_um[1] as f32) * 1e-6_f32),
                    DetMath::canonicalize_f32((local.translation_um[2] as f32) * 1e-6_f32),
                ];
                let rot_m = p_rot.rotate_vec3(offset_m);
                let pos = [
                    p_pos[0].saturating_add(DetMath::round_f32(rot_m[0] * 1_000_000.0) as i64),
                    p_pos[1].saturating_add(DetMath::round_f32(rot_m[1] * 1_000_000.0) as i64),
                    p_pos[2].saturating_add(DetMath::round_f32(rot_m[2] * 1_000_000.0) as i64),
                ];
                model_positions_um.push(pos);
                model_rotations.push((p_rot * local.rotation).normalize());
            } else {
                model_positions_um.push(local.translation_um);
                model_rotations.push(local.rotation.normalize());
            }
        }

        Self {
            local_bones,
            model_positions_um,
            model_rotations,
        }
    }

    /// Computes a bit-exact BLAKE3 digest over all evaluated local and model-space bone transforms.
    pub fn blake3_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_ANIM_POSE_V1");
        hasher.update(&(self.local_bones.len() as u64).to_le_bytes());
        for (idx, local) in self.local_bones.iter().enumerate() {
            for v in local.translation_um {
                hasher.update(&v.to_le_bytes());
            }
            for c in [
                local.rotation.x,
                local.rotation.y,
                local.rotation.z,
                local.rotation.w,
            ] {
                hasher.update(&DetMath::canonicalize_f32(c).to_bits().to_le_bytes());
            }
            for s in local.scale {
                hasher.update(&DetMath::canonicalize_f32(s).to_bits().to_le_bytes());
            }
            for v in self.model_positions_um[idx] {
                hasher.update(&v.to_le_bytes());
            }
            let mr = self.model_rotations[idx];
            for c in [mr.x, mr.y, mr.z, mr.w] {
                hasher.update(&DetMath::canonicalize_f32(c).to_bits().to_le_bytes());
            }
        }
        *hasher.finalize().as_bytes()
    }
}
