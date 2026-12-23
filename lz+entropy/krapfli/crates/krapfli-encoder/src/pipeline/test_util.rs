#![allow(
// SPDX-License-Identifier: MIT
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
//! Builders shared by the pipeline unit tests.

use super::*;
use crate::seeds::SeedKind;

pub(super) fn config<'a>(data: &'a [u8], seeds: &'a [Seed]) -> PipelineConfig<'a> {
    PipelineConfig {
        data,
        original: None,
        seeds,
        effort: Effort { level: 1, seed: 0 },
        iterations: 1,
        threads: 1,
        deadline: None,
        cancel: None,
        max_memory_bytes: Limits::DEFAULT_MAX_MEMORY,
        optimizer_memory: None,
        stage: None,
    }
}

pub(super) fn fresh<'a>(cfg: &'a PipelineConfig<'a>) -> Run<'a> {
    Run {
        cfg,
        hit: AtomicBool::new(false),
        inner: AtomicU32::new(1),
        dict: None,
        tables: Arc::default(),
    }
}

pub(super) fn manual_seed(kind: SeedKind, role: Role) -> Seed {
    Seed {
        label: "manual".to_string(),
        kind,
        role,
        optimize: false,
        group: 1,
        derive: crate::seeds::Derive::Never,
    }
}
