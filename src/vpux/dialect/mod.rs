//! The vpux dialects' op surfaces (wave 4+): typed accessors + builders
//! translated from the dialect tablegen (.td) definitions. The registry
//! (`src/vpux/ir/registry.rs`) carries the op DEFINITIONS; this module
//! carries the op BEHAVIOR the passes build on.

pub mod ie;
pub mod ie_shape;
pub mod layout_info;
pub mod vpu;
