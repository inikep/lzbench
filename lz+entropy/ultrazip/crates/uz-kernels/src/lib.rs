//! Core primitives for UltraZip v2.

mod affinity;
pub mod arena;
pub mod coder;
pub mod crc32;
pub mod error;
pub mod fixed_math;
pub mod memory_plan;
pub mod sample;
pub mod sha256;
pub mod simd;
pub mod stream_desc;
pub mod tables;
pub mod threads;

pub use affinity::CorePreference;
pub use arena::{AlignedBuf, ZeroDeltaTable};
pub use error::{Error, Result};
pub use memory_plan::{MemoryBudget, MemoryPlan, Tier};
pub use simd::cpu_runs_this_build;
pub use stream_desc::{EventCursor, PositionedEvent, StreamDescriptor, StreamEvent, StreamKind};
pub use threads::{SpareThreads, ThreadSlot};
