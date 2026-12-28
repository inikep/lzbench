//! Core primitives for UltraZip v2.

pub mod arena;
pub mod bb_rans;
pub mod coder;
pub mod crc32;
pub mod error;
pub mod fixed_math;
pub mod memory_plan;
pub mod simd;
pub mod stream_desc;
pub mod tables;
pub mod threads;

pub use arena::{AlignedBuf, ZeroDeltaTable};
pub use error::{Error, Result};
pub use memory_plan::{MemoryBudget, MemoryPlan, Tier};
pub use simd::{CpuFeatures, CpuKernelTable, SimdLevel};
pub use stream_desc::{EventCursor, PositionedEvent, StreamDescriptor, StreamEvent, StreamKind};
pub use threads::{SpareThreads, ThreadSlot};
