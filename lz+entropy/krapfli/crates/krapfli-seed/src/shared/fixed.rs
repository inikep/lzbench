// SPDX-License-Identifier: MIT
//! Fixed-size heap tables whose length is part of their type.
//!
//! A `Box<[T; N]>` indexed by a value the compiler can bound (a `u8`, or a key
//! masked below `N`) needs no bounds check, and unlike a `Vec` it cannot be
//! resized by accident. These helpers build such tables through a `Vec` so a
//! zero fill reaches the allocator as a zeroed allocation instead of a copy of
//! a stack array.

use alloc::boxed::Box;

/// Allocates a fixed-size table filled with `initial`.
#[inline]
pub(crate) fn fixed_table<T: Copy, const N: usize>(initial: T) -> Box<[T; N]> {
    // The conversion cannot fail: the Vec has exactly N entries. The fallback
    // builds the same table through the stack instead of panicking.
    crate::checked::filled(initial, N)
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| Box::new([initial; N]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_fixed_tables_initialize_every_entry() {
        assert_eq!(*fixed_table::<u32, 4>(0), [0; 4]);
        assert_eq!(*fixed_table::<u32, 4>(7), [7; 4]);
        assert_eq!(*fixed_table::<u32, 0>(7), [0_u32; 0]);
    }
}
