//! The codecs export their C functions with `#[no_mangle]`; referencing each
//! crate here is enough for them to end up in liblzbench_rust.

#[cfg(feature = "density")]
pub use density_rs;
#[cfg(feature = "krapfli")]
pub use krapfli_ffi;
#[cfg(feature = "mbrotli")]
pub use mbrotli_ffi;
#[cfg(feature = "mzstd")]
pub use mzstd_ffi;
#[cfg(feature = "pulsar")]
pub use pulsar;
#[cfg(feature = "ultrazip")]
pub use ultrazip_ffi;
#[cfg(feature = "zmash")]
pub use zmash_ffi;
