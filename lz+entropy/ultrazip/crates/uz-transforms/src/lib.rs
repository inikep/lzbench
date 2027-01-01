//! Reversible structural transforms and stream scanning for UltraZip v2.
//!
//! The legacy representation engine (`repr`, `c_wrt`, `c_reorder`) is built on the shared
//! `uz_kernels` error, result, and CRC types. The new modules (`scanner`, `bcj`, `wrt`, `dag`)
//! sit on top of it and give the model layer one owned, generic entry point.
//!
//! The `encode` feature (on by default) builds the encoder side. Without it the crate only
//! exposes the undo path used by decode-only programs such as the Hutter SFX stub.

// The imported legacy engine keeps its original style; it is verified by its own round-trip
// tests rather than restyled, so the stylistic lint groups are relaxed for these modules only.
// Encoder helpers inside them stay compiled in decode-only builds, hence `dead_code`.
#[cfg(feature = "encode")]
#[allow(clippy::all, clippy::pedantic, dead_code)]
pub mod c_reorder;
#[allow(clippy::all, clippy::pedantic, dead_code)]
pub mod c_wrt;
#[allow(clippy::all, clippy::pedantic, dead_code)]
pub mod repr;

pub mod bcj;
pub mod dag;
#[cfg(feature = "encode")]
pub mod scanner;
pub mod wrt;

#[cfg(feature = "encode")]
pub use dag::{
    Prepared, PwPending, Staged, apply_owned, apply_owned_cm_with_meta, apply_owned_staged,
    scan_and_prepare,
};
pub use dag::{
    REPR_REORDER_WRT_CM, REPR_WIKI_META_WRT_CM, is_pw_repr, undo_owned, undo_owned_bounded,
    undo_owned_shared, undo_owned_shared_bounded, undo_owned_shared_into,
    undo_owned_shared_into_bounded,
};
pub use repr::pred_wrt::SharedPwDict;
#[cfg(feature = "encode")]
pub use scanner::{ScanResult, scan_segment};
pub use wrt::WrtProfile;
