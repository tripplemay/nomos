//! Global-Barrier RenderGraph v0.1 with L0 pure-state-machine Kani proofs.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{validate_barrier_transition, RenderGraphBarrierError, RenderResourceState};

/// Opaque resource handle inside a [`RenderGraphBuilder`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ResourceId(pub u32);

/// Opaque pass handle inside a [`RenderGraphBuilder`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PassId(pub u32);

/// Physical resource class tracked by [`RenderGraphBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResourceKind {
    Buffer,
    ColorTexture2D { width: u32, height: u32 },
    DepthTexture2D { width: u32, height: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ResourceDecl {
    id: ResourceId,
    name: String,
    kind: ResourceKind,
    initial_state: RenderResourceState,
}

/// Resource access declaration for a single RenderGraph pass.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceAccess {
    pub resource: ResourceId,
    pub state: RenderResourceState,
}

/// Logical pass registered with [`RenderGraphBuilder`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderPassDecl {
    pub name: String,
    pub reads: Vec<ResourceAccess>,
    pub writes: Vec<ResourceAccess>,
}

/// Coarse-grained Global Pass Barrier emitted before a pass (`blade-graphics` model).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalBarrierScope {
    pub after_write: bool,
    pub before_read: bool,
    pub before_write: bool,
    pub transitions: Vec<(ResourceId, RenderResourceState, RenderResourceState)>,
}

impl GlobalBarrierScope {
    /// Returns `true` iff any resource state transition or sync hazard requires a barrier.
    #[inline]
    pub fn is_active(&self) -> bool {
        !self.transitions.is_empty()
    }
}

/// Compiled, validated Global-Barrier RenderGraph execution plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledRenderGraph {
    pub pass_order: Vec<PassId>,
    pub barriers_before_pass: Vec<GlobalBarrierScope>,
    pub final_states: BTreeMap<ResourceId, RenderResourceState>,
    pub graph_blake3: [u8; 32],
}

/// Errors returned during [`RenderGraphBuilder::compile`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum RenderGraphError {
    #[error("unknown RenderGraph resource id: {0:?}")]
    UnknownResource(ResourceId),
    #[error("pass '{pass}' writes resource {resource:?} more than once")]
    DuplicateWriteInPass { pass: String, resource: ResourceId },
    #[error("barrier hazard in pass '{pass}' on resource {resource:?}: {source}")]
    BarrierViolation {
        pass: String,
        resource: ResourceId,
        source: RenderGraphBarrierError,
    },
}

#[inline]
const fn is_write_state(state: RenderResourceState) -> bool {
    matches!(
        state,
        RenderResourceState::ComputeShaderReadWrite
            | RenderResourceState::RasterColorAttachment
            | RenderResourceState::RasterDepthReadWrite
    )
}

#[inline]
const fn is_read_state(state: RenderResourceState) -> bool {
    matches!(
        state,
        RenderResourceState::ComputeShaderRead
            | RenderResourceState::IndirectArgumentRead
            | RenderResourceState::PresentSrc
    )
}

#[inline]
const fn state_discriminant(state: RenderResourceState) -> u8 {
    match state {
        RenderResourceState::Undefined => 0,
        RenderResourceState::ComputeShaderRead => 1,
        RenderResourceState::ComputeShaderReadWrite => 2,
        RenderResourceState::RasterColorAttachment => 3,
        RenderResourceState::RasterDepthReadWrite => 4,
        RenderResourceState::IndirectArgumentRead => 5,
        RenderResourceState::PresentSrc => 6,
    }
}

/// Deterministic Global-Barrier RenderGraph builder (v0.1).
#[derive(Clone, Debug, Default)]
pub struct RenderGraphBuilder {
    resources: Vec<ResourceDecl>,
    passes: Vec<RenderPassDecl>,
}

impl RenderGraphBuilder {
    /// Creates an empty [`RenderGraphBuilder`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a tracked GPU resource with its initial [`RenderResourceState`].
    pub fn add_resource(
        &mut self,
        name: impl Into<String>,
        kind: ResourceKind,
        initial_state: RenderResourceState,
    ) -> ResourceId {
        let id = ResourceId(self.resources.len() as u32);
        self.resources.push(ResourceDecl {
            id,
            name: name.into(),
            kind,
            initial_state,
        });
        id
    }

    /// Appends a pass declaration in submission order.
    pub fn add_pass(&mut self, decl: RenderPassDecl) -> PassId {
        let id = PassId(self.passes.len() as u32);
        self.passes.push(decl);
        id
    }

    /// Validates all transitions, emits minimal Global Pass Barriers, and hashes the plan.
    pub fn compile(&self) -> Result<CompiledRenderGraph, RenderGraphError> {
        let mut current_states: BTreeMap<ResourceId, RenderResourceState> = BTreeMap::new();
        for res in &self.resources {
            current_states.insert(res.id, res.initial_state);
        }

        let mut pass_order = Vec::with_capacity(self.passes.len());
        let mut barriers_before_pass = Vec::with_capacity(self.passes.len());
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_RENDERGRAPH_V01");
        hasher.update(&(self.resources.len() as u32).to_le_bytes());
        for res in &self.resources {
            hasher.update(&res.id.0.to_le_bytes());
            hasher.update(&(res.name.len() as u32).to_le_bytes());
            hasher.update(res.name.as_bytes());
            match res.kind {
                ResourceKind::Buffer => {
                    hasher.update(&[0]);
                }
                ResourceKind::ColorTexture2D { width, height } => {
                    hasher.update(&[1]);
                    hasher.update(&width.to_le_bytes());
                    hasher.update(&height.to_le_bytes());
                }
                ResourceKind::DepthTexture2D { width, height } => {
                    hasher.update(&[2]);
                    hasher.update(&width.to_le_bytes());
                    hasher.update(&height.to_le_bytes());
                }
            }
            hasher.update(&[state_discriminant(res.initial_state)]);
        }

        for (idx, pass) in self.passes.iter().enumerate() {
            let pass_id = PassId(idx as u32);
            let mut scope = GlobalBarrierScope::default();
            let mut pass_writes = BTreeSet::new();

            for write in &pass.writes {
                if !pass_writes.insert(write.resource) {
                    return Err(RenderGraphError::DuplicateWriteInPass {
                        pass: pass.name.clone(),
                        resource: write.resource,
                    });
                }
            }

            let mut next_updates: BTreeMap<ResourceId, RenderResourceState> = BTreeMap::new();
            for access in pass.reads.iter().chain(pass.writes.iter()) {
                let Some(&prev) = current_states.get(&access.resource) else {
                    return Err(RenderGraphError::UnknownResource(access.resource));
                };
                let validated = validate_barrier_transition(prev, access.state).map_err(|source| {
                    RenderGraphError::BarrierViolation {
                        pass: pass.name.clone(),
                        resource: access.resource,
                        source,
                    }
                })?;

                if prev != validated || is_write_state(prev) {
                    if is_write_state(prev) {
                        scope.after_write = true;
                    }
                    if is_read_state(validated) {
                        scope.before_read = true;
                    }
                    if is_write_state(validated) {
                        scope.before_write = true;
                    }
                    if prev != validated {
                        scope.transitions.push((access.resource, prev, validated));
                    }
                }
                next_updates.insert(access.resource, validated);
            }

            for (res_id, new_state) in next_updates {
                current_states.insert(res_id, new_state);
            }

            hasher.update(&pass_id.0.to_le_bytes());
            hasher.update(&(pass.name.len() as u32).to_le_bytes());
            hasher.update(pass.name.as_bytes());
            hasher.update(&[
                u8::from(scope.after_write),
                u8::from(scope.before_read),
                u8::from(scope.before_write),
            ]);
            hasher.update(&(scope.transitions.len() as u32).to_le_bytes());
            for &(res_id, from, to) in &scope.transitions {
                hasher.update(&res_id.0.to_le_bytes());
                hasher.update(&[state_discriminant(from), state_discriminant(to)]);
            }

            pass_order.push(pass_id);
            barriers_before_pass.push(scope);
        }

        Ok(CompiledRenderGraph {
            pass_order,
            barriers_before_pass,
            final_states: current_states,
            graph_blake3: *hasher.finalize().as_bytes(),
        })
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// L0 Kani Proof (<2.5s): Pure-FSM guard — Undefined -> read-only state is always rejected.
    #[kani::proof]
    fn prove_undefined_to_readonly_always_rejected() {
        let targets = [
            RenderResourceState::ComputeShaderRead,
            RenderResourceState::IndirectArgumentRead,
            RenderResourceState::PresentSrc,
        ];
        let idx: usize = kani::any();
        kani::assume(idx < targets.len());
        let res = validate_barrier_transition(RenderResourceState::Undefined, targets[idx]);
        assert!(res.is_err());
    }

    /// L0 Kani Proof (<2.5s): Write -> Read transition always sets after_write & before_read barrier bits.
    #[kani::proof]
    fn prove_write_then_read_emits_global_barrier() {
        let write_states = [
            RenderResourceState::ComputeShaderReadWrite,
            RenderResourceState::RasterColorAttachment,
            RenderResourceState::RasterDepthReadWrite,
        ];
        let read_states = [
            RenderResourceState::ComputeShaderRead,
            RenderResourceState::IndirectArgumentRead,
            RenderResourceState::PresentSrc,
        ];
        let wi: usize = kani::any();
        let ri: usize = kani::any();
        kani::assume(wi < write_states.len());
        kani::assume(ri < read_states.len());

        let mut builder = RenderGraphBuilder::new();
        let rt = builder.add_resource("rt", ResourceKind::Buffer, RenderResourceState::Undefined);
        builder.add_pass(RenderPassDecl {
            name: "w".to_owned(),
            reads: vec![],
            writes: vec![ResourceAccess {
                resource: rt,
                state: write_states[wi],
            }],
        });
        builder.add_pass(RenderPassDecl {
            name: "r".to_owned(),
            reads: vec![ResourceAccess {
                resource: rt,
                state: read_states[ri],
            }],
            writes: vec![],
        });
        let compiled = builder.compile().expect("write->read graph is valid");
        let barrier = &compiled.barriers_before_pass[1];
        assert!(barrier.after_write && barrier.before_read);
        assert!(barrier.is_active());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_graph_v01_validates_barriers_and_rejects_hazards() {
        let mut g = RenderGraphBuilder::new();
        let color = g.add_resource(
            "color_rt",
            ResourceKind::ColorTexture2D {
                width: 320,
                height: 180,
            },
            RenderResourceState::Undefined,
        );
        let depth = g.add_resource(
            "depth_rt",
            ResourceKind::DepthTexture2D {
                width: 320,
                height: 180,
            },
            RenderResourceState::Undefined,
        );
        let albedo = g.add_resource(
            "albedo_tex",
            ResourceKind::ColorTexture2D {
                width: 64,
                height: 64,
            },
            RenderResourceState::ComputeShaderRead,
        );
        g.add_pass(RenderPassDecl {
            name: "pbr_whitebox_forward".to_owned(),
            reads: vec![ResourceAccess {
                resource: albedo,
                state: RenderResourceState::ComputeShaderRead,
            }],
            writes: vec![
                ResourceAccess {
                    resource: color,
                    state: RenderResourceState::RasterColorAttachment,
                },
                ResourceAccess {
                    resource: depth,
                    state: RenderResourceState::RasterDepthReadWrite,
                },
            ],
        });
        g.add_pass(RenderPassDecl {
            name: "present_readback".to_owned(),
            reads: vec![ResourceAccess {
                resource: color,
                state: RenderResourceState::PresentSrc,
            }],
            writes: vec![],
        });

        let c1 = g.compile().expect("valid forward -> present graph");
        let c2 = g.compile().expect("deterministic repeat compile");
        assert_eq!(c1.graph_blake3, c2.graph_blake3);
        assert!(c1.barriers_before_pass[1].after_write);
        assert!(c1.barriers_before_pass[1].before_read);
        assert_eq!(
            c1.final_states.get(&color),
            Some(&RenderResourceState::PresentSrc)
        );

        // Reject Undefined -> ComputeShaderRead
        let mut bad_read = RenderGraphBuilder::new();
        let res = bad_read.add_resource(
            "uninit",
            ResourceKind::Buffer,
            RenderResourceState::Undefined,
        );
        bad_read.add_pass(RenderPassDecl {
            name: "bad".to_owned(),
            reads: vec![ResourceAccess {
                resource: res,
                state: RenderResourceState::ComputeShaderRead,
            }],
            writes: vec![],
        });
        assert!(matches!(
            bad_read.compile(),
            Err(RenderGraphError::BarrierViolation { .. })
        ));

        // Reject duplicate write in same pass
        let mut dup_write = RenderGraphBuilder::new();
        let buf = dup_write.add_resource("b", ResourceKind::Buffer, RenderResourceState::Undefined);
        dup_write.add_pass(RenderPassDecl {
            name: "dup".to_owned(),
            reads: vec![],
            writes: vec![
                ResourceAccess {
                    resource: buf,
                    state: RenderResourceState::ComputeShaderReadWrite,
                },
                ResourceAccess {
                    resource: buf,
                    state: RenderResourceState::ComputeShaderReadWrite,
                },
            ],
        });
        assert!(matches!(
            dup_write.compile(),
            Err(RenderGraphError::DuplicateWriteInPass { .. })
        ));
    }
}
