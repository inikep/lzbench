//! The few things around memory that Rust only offers as unsafe functions, in a form that is safe to use:
//! SIMD loads and stores that take arrays instead of pointers, large structures of zeros on the heap, which wait for the next
//! user when nobody needs them any more, and tables that are made once for the whole program.
#![allow(dead_code)]
use crate::common::no_unrolling;
use crate::cpu::hidden;
use crate::deflate::{Buffers, EngineParts, SPARES};
use crate::inflate::{Decompressor, Few, Lanes};
use alloc::alloc::{Layout, alloc_zeroed, dealloc};
#[cfg(test)]
use alloc::boxed::Box;
use core::marker::PhantomData;
use core::mem::ManuallyDrop;
use core::ops::{Deref, DerefMut};
use core::ptr::{NonNull, null_mut};

/// Types for which any bytes are a valid value, and which have no padding
///
/// # Safety
/// That has to be true.
pub(crate) unsafe trait Plain: Copy {}
macro_rules! plain {
    ($($t:ty)*) => {$(
        // SAFETY: numbers
        unsafe impl Plain for $t {}
        // SAFETY: any bytes are valid
        unsafe impl Zeroable for $t {
            #[cfg(test)]
            fn spoil(all: &mut [$t], junk: &mut Junk) {
                let first = all.len().min(if cfg!(miri) { 50 } else { 5000 });
                for x in &mut all[..first] {
                    let mut bytes = x.to_ne_bytes();
                    junk(&mut bytes);
                    *x = <$t>::from_ne_bytes(bytes);
                }
                repeat(all, first);
            }
        }
    )*};
}
plain!(u8 i8 u16 i16 u32 i32 u64 i64 usize);
// SAFETY: arrays have no padding between their elements
unsafe impl<T: Plain, const N: usize> Plain for [T; N] {}

/// `plain_struct! { Name { field: type, ... } }` is the same for a structure that consists of nothing but numbers.
macro_rules! plain_struct {
    ($name:ident $(<$p:ty>)? { $($f:ident: $t:ty),* $(,)? }) => {
        const _: () = {
            #[allow(dead_code)]
            fn check(s: &$name$(<$p>)?) {
                fn plain<T: crate::mem::Plain>(_: &T) {}
                let $name { $($f),* } = s; // This doesn't compile if a field is missing in the list.
                $(plain($f);)* // This takes the real type of the field, whatever the list says.
                $(let _: &$t = $f;)* // And the sizes below are those of the real types.
            }
            assert!(size_of::<$name$(<$p>)?>() == 0 $(+ size_of::<$t>())*, "There is padding between the fields.");
        };
        // SAFETY: any bytes are valid for all fields, and there is nothing else.
        #[allow(unsafe_code)]
        unsafe impl crate::mem::Plain for $name$(<$p>)? {}
    };
}
/// The same memory as another type. What it has then is whatever the bytes there mean.
#[inline(always)]
pub(crate) fn seen_as<T: Plain, U: Plain>(memory: &mut T) -> &mut U {
    const { assert!(size_of::<U>() <= size_of::<T>() && align_of::<U>() <= align_of::<T>()) };
    // SAFETY: it is large enough, begins at the right place, and any bytes are valid for both.
    unsafe { &mut *core::ptr::from_mut(memory).cast() }
}

/// Types for which zeros are a valid value, and of which a copy is as good as the original. The macro `zeroable!` implements it
/// for structures.
///
/// # Safety
/// That has to be true.
pub(crate) unsafe trait Zeroable: Sized {
    /// Puts junk everywhere, but only valid values.
    #[cfg(test)]
    fn spoil(all: &mut [Self], junk: &mut Junk);
}
// SAFETY: zeros are valid for each element.
unsafe impl<T: Zeroable, const N: usize> Zeroable for [T; N] {
    #[cfg(test)]
    fn spoil(all: &mut [[T; N]], junk: &mut Junk) {
        T::spoil(all.as_flattened_mut(), junk);
    }
}
// SAFETY: false
unsafe impl Zeroable for bool {
    #[cfg(test)]
    fn spoil(all: &mut [bool], junk: &mut Junk) {
        for x in all {
            let mut byte = [0];
            junk(&mut byte);
            *x = byte[0] % 2 != 0;
        }
    }
}

/// Unit tests change what earlier inputs have left in memory, because nothing may depend on it. This writes the bytes for one
/// number after the other.
#[cfg(test)]
pub(crate) type Junk<'a> = dyn FnMut(&mut [u8]) + 'a;
/// Puts junk into all of this. Whoever has memory with something in it that has to stay does more than that.
#[cfg(test)]
pub(crate) fn spoil<T: Zeroable>(memory: &mut T, junk: &mut Junk) {
    T::spoil(core::slice::from_mut(memory), junk);
}

/// Puts the first ones of these into the others, again and again: Miri copies faster than it runs code.
#[cfg(test)]
pub(crate) fn repeat<T: Zeroable>(all: &mut [T], first: usize) {
    let (from, mut done) = (all.as_mut_ptr(), first);
    while done < all.len() {
        let more = done.min(all.len() - done);
        // SAFETY: both parts are in the slice, one behind the other, and such types can be copied.
        unsafe { from.copy_to_nonoverlapping(from.add(done), more) };
        done += more;
    }
}
/// Whether there is nothing in here. Miri compares large pieces of memory much faster than it runs code for each number.
#[cfg(test)]
pub(crate) fn is_zero<T: Zeroable + Clone + PartialEq + Default>(numbers: &[T]) -> bool {
    *numbers == *std::vec![T::default(); numbers.len()]
}

/// `zeroable! { struct ... }` defines a structure that may begin as zeros, if all of its fields allow that. The last one may have a
/// type that is a parameter. `zeroable! { @check Name { field: type, ... } }` does the same for one that is already defined.
macro_rules! zeroable {
    (@check $name:ident $(<$p:ident>)? { $($f:ident: $t:ty),* $(,)? }) => {
        const _: () = {
            #[allow(dead_code)]
            fn check$(<$p: crate::mem::Zeroable>)?(s: &$name$(<$p>)?) {
                fn zeroable<T: crate::mem::Zeroable>(_: &T) {}
                let $name { $($f),* } = s; // This doesn't compile if a field is missing in the list.
                $(zeroable($f);)* // This takes the real type of the field, whatever the list says.
            }
        };
        // SAFETY: zeros are valid for all fields.
        #[allow(unsafe_code)]
        unsafe impl$(<$p: crate::mem::Zeroable>)? crate::mem::Zeroable for $name$(<$p>)? {
            #[cfg(test)]
            fn spoil(all: &mut [Self], junk: &mut crate::mem::Junk) {
                let first = all.len().min(if cfg!(miri) { 5 } else { all.len() });
                for $name { $($f),* } in &mut all[..first] {
                    $(crate::mem::spoil($f, junk);)*
                }
                crate::mem::repeat(all, first);
            }
        }
    };
    (
        $(#[$m:meta])*
        $v:vis struct $name:ident $(<$p:ident: ?Sized = $any:ty>)? { $($(#[$fm:meta])* $fv:vis $f:ident: $t:ty),* $(,)? }
    ) => {
        $(#[$m])*
        $v struct $name$(<$p: ?Sized = $any>)? { $($(#[$fm])* $fv $f: $t),* }
        zeroable! { @check $name$(<$p>)? { $($f: $t),* } }
    };
}

/// A box for a structure that begins as zeros, at a multiple of [`LINE`] bytes, or of 4096 if it is [`LARGE`]
#[repr(transparent)]
pub(crate) struct Heap<T>(NonNull<T>);
// SAFETY: nobody else has a pointer to the value, like with other boxes.
unsafe impl<T: Send> Send for Heap<T> {}
// SAFETY: the same
unsafe impl<T: Sync> Sync for Heap<T> {}
impl<T: Zeroable> Heap<T> {
    /// `None` if memory runs out
    pub(crate) fn new() -> Option<Heap<T>> {
        // SAFETY: this is memory for a T, which allows zeros.
        NonNull::new(unsafe { zeros(const { block::<T>() }) }.cast()).map(Heap)
    }
}
impl<T> Drop for Heap<T> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: nobody uses it after this, and `zeros` has made it.
        unsafe { free(self.0.as_ptr().cast(), const { block::<T>() }) }
    }
}
impl<T> Deref for Heap<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: there is a value, and it only changes through this box.
        unsafe { self.0.as_ref() }
    }
}
impl<T> DerefMut for Heap<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: there is a value, and it only changes through this box.
        unsafe { self.0.as_mut() }
    }
}
/// A structure of zeros, made right on the heap
#[cfg(test)]
pub(crate) fn zeroed<T: Zeroable>() -> Option<Box<T>> {
    const { assert!(size_of::<T>() != 0) };
    // SAFETY: the memory has the size and alignment of T, and T allows zeros.
    unsafe {
        let p = alloc_zeroed(Layout::new::<T>()).cast::<T>();
        if p.is_null() { None } else { Some(Box::from_raw(p)) }
    }
}
/// Makes everything 0.
#[inline(always)]
pub(crate) fn clear<T: Zeroable>(memory: &mut T) {
    // SAFETY: a T allows zeros.
    unsafe { core::ptr::from_mut(memory).write_bytes(0, 1) }
}
/// Moves the last `n` bytes in front of `end` to the start, so that there is room behind them.
#[inline(never)]
pub(crate) fn keep(data: &mut [u8], end: &mut usize, n: usize) {
    debug_assert!(n <= *end && *end <= data.len());
    // This says the same in a way that can't fail, which takes less code.
    let to = (*end).min(data.len());
    data.copy_within(to.saturating_sub(n)..to, 0);
    *end = n;
}
/// How many bytes a line of the cache has. Vectors that lie in two of them take longer. In a large block from glibc, that would be every
/// second one with 32 bytes, because such blocks begin 16 bytes behind the start of a page.
const LINE: usize = 64;
/// A structure with so many bytes begins where a page of memory does, so that its parts can do that, too.
const LARGE: usize = 1 << 22;
/// A structure of this size, or in a block of this size, begins at a multiple of so many bytes.
const fn line(size: usize) -> usize {
    if size >= LARGE { 4096 } else { LINE }
}
/// How many bytes the allocator gives for a structure. If it had to align them like that, Rust's own one would write all the zeros itself,
/// although new memory from the system has them already, and is only in use where somebody writes to it. So it gives one line more, and
/// [`zeros`] looks for the place.
const fn block<T>() -> usize {
    assert!(size_of::<T>() != 0 && align_of::<T>() <= LINE);
    let size = size_of::<T>() + line(size_of::<T>());
    // All others only know the size of the block.
    assert!(line(size) == line(size_of::<T>()));
    assert!(Layout::from_size_align(size, align_of::<usize>()).is_ok());
    size
}
/// # Safety
/// The size comes from [`block`].
unsafe fn layout(size: usize) -> Layout {
    // SAFETY: `block` has made sure of that.
    unsafe { Layout::from_size_align_unchecked(size, align_of::<usize>()) }
}
#[cfg(all(miri, not(zmash_without_miri)))]
unsafe extern "Rust" {
    fn miri_promise_symbolic_alignment(p: *const (), align: usize);
}
/// Memory for a structure, or null if that runs out. The two bytes in front of it say how far behind the start of the block it is.
///
/// # Safety
/// The size comes from [`block`].
#[inline(never)]
unsafe fn zeros(size: usize) -> *mut u8 {
    // SAFETY: what the caller promises. In front of the structure, there is at most the line that `block` has added, and at least as
    // much as what the block itself is aligned to, so there is room for the two bytes.
    unsafe {
        let block = alloc_zeroed(layout(size));
        if block.is_null() {
            return block;
        }
        let line = line(size);
        let skip = line - (block.addr() & (line - 1));
        let p = block.add(skip);
        // With -Zmiri-symbolic-alignment-check, Miri only believes what the allocator has promised, unless somebody else does. It checks that.
        #[cfg(all(miri, not(zmash_without_miri)))]
        miri_promise_symbolic_alignment(p.cast(), line);
        p.sub(2).cast::<u16>().write(skip as u16);
        p
    }
}
/// Gives it back to the allocator.
///
/// # Safety
/// It comes from [`zeros`] with the same size, and nobody uses it any more.
#[inline(never)]
unsafe fn free(p: *mut u8, size: usize) {
    // SAFETY: what the caller promises
    unsafe { dealloc(p.sub(p.sub(2).cast::<u16>().read() as usize), layout(size)) }
}

/// Types whose memory waits for the next one of them when it isn't needed any more. The macro `reused!` implements it.
///
/// Many programs make a new compressor for each message. Getting its memory and clearing it would take longer than a small message,
/// and what the last one has left there is as good as zeros.
///
/// # Safety
/// The place with this number in [`SPARES`] is only for this type, and has its size.
pub(crate) unsafe trait Reusable: Zeroable + Send + 'static {
    const NUMBER: usize;
}
/// `reused! { static SPARES; struct One { a: Type, b: Other } struct Two { c: Third } }` makes the list of places for all such types, one for
/// each of them, and these structs. Each struct gives back what is in it, but `struct Two in Other` leaves that to the type `Other`.
macro_rules! reused {
    (@drop $all:ident $parts:ident in $whole:ident $($numbers:tt)*) => {};
    (@drop $all:ident $parts:ident $($numbers:tt)*) => {
        impl Drop for $parts {
            #[inline(always)]
            fn drop(&mut self) {
                // The places in the order of the fields
                const NUMBERS: &[usize] = &$($numbers)*;
                let (first, last) = (NUMBERS[0], NUMBERS[NUMBERS.len() - 1]);
                // SAFETY: this is a C struct, and each of its fields is the pointer of a box, or null.
                #[allow(unsafe_code)]
                unsafe { crate::mem::give_back(&$all[first..=last], core::ptr::from_mut(self).cast()) }
            }
        }
    };
    ($(#[$m:meta])* static $all:ident; $($(#[$s:meta])* struct $parts:ident $(in $whole:ident)? { $($(#[$t:meta])* $name:ident: $type:ty),* $(,)? })*) => {
        #[allow(non_camel_case_types)]
        enum Number { $($($(#[$t])* $name,)*)* All }
        $(#[$m])*
        pub(crate) static $all: [crate::mem::Spare; Number::All as usize] = [$($($(#[$t])* crate::mem::Spare::new::<$type>(),)*)*];
        $(
            $(#[$s])*
            #[repr(C)]
            #[derive(Default)]
            pub(crate) struct $parts { $($(#[$t])* pub(crate) $name: crate::mem::Part<$type>),* }
            impl $parts {
                pub(crate) const fn new() -> $parts {
                    $parts { $($(#[$t])* $name: crate::mem::Part::new(None)),* }
                }
                /// Those that there are
                #[cfg(test)]
                #[allow(dead_code)] // Not every struct has a test that asks for them.
                pub(crate) fn all(&mut self) -> impl Iterator<Item = &mut dyn crate::mem::AnyPart> {
                    let all = [$($(#[$t])* self.$name.as_mut().map(|part| part as &mut dyn crate::mem::AnyPart)),*];
                    all.into_iter().flatten()
                }
            }
            reused!(@drop $all $parts $(in $whole)? [$($(#[$t])* { Number::$name as usize }),*]);
        )*
        $($(
            $(#[$t])*
            // SAFETY: that's how the list is made.
            #[allow(unsafe_code)]
            unsafe impl crate::mem::Reusable for $type {
                const NUMBER: usize = Number::$name as usize;
            }
        )*)*
    };
}

/// A place where memory for one value can wait
pub(crate) struct Spare {
    place: Place,
    size: usize,
}
impl Spare {
    pub(crate) const fn new<T>() -> Spare {
        Spare { place: Place::new(null_mut()), size: const { block::<T>() } }
    }
}

/// A box for one of these types
#[repr(transparent)]
pub(crate) struct Reused<T: Reusable>(ManuallyDrop<Heap<T>>);
impl<T: Reusable> Reused<T> {
    /// It has zeros in it, or whatever its last user has left. `None` if memory runs out
    #[inline(always)]
    pub(crate) fn new() -> Option<Reused<T>> {
        // This is memory for a T, which allows zeros, and only `drop` lets others wait there.
        NonNull::new(take(T::NUMBER).cast()).map(|p| Reused(ManuallyDrop::new(Heap(p))))
    }
    /// What is there already, or else a new one
    #[inline(always)]
    pub(crate) fn get(memory: &mut Option<Reused<T>>) -> Option<&mut T> {
        if memory.is_none() {
            *memory = Reused::new();
        }
        memory.as_deref_mut()
    }
    /// The same with less code, for what isn't needed for every message
    #[inline(always)]
    pub(crate) fn find(memory: &mut Option<Reused<T>>) -> Option<&mut T> {
        // SAFETY: this is the pointer of a box, or null for `None`, and `fill` puts memory for a T there.
        unsafe { fill(&mut *core::ptr::from_mut(memory).cast::<*mut u8>(), T::NUMBER).cast::<T>().as_mut() }
    }
}
impl<T: Reusable> Drop for Reused<T> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: nobody uses it after this, and it is memory for a T.
        unsafe { put(&SPARES[T::NUMBER], self.0.0.as_ptr().cast()) }
    }
}
impl<T: Reusable> Deref for Reused<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}
impl<T: Reusable> DerefMut for Reused<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// Tests want to know whose memory somebody has got.
#[cfg(test)]
pub(crate) trait AnyPart {
    fn place(&self) -> usize;
    fn size(&self) -> usize;
    /// Makes it what new memory is.
    fn clear(&mut self);
}
#[cfg(test)]
impl<T: Reusable> AnyPart for Reused<T> {
    fn place(&self) -> usize {
        core::ptr::from_ref::<T>(self).addr()
    }
    fn size(&self) -> usize {
        size_of::<T>()
    }
    fn clear(&mut self) {
        spoil::<T>(self, &mut |bytes| bytes.fill(0));
    }
}

/// The memory that waits in the place with this number, or else new memory, or null if that runs out
#[inline(never)]
fn take(number: usize) -> *mut u8 {
    let Some(Spare { place, size }) = SPARES.get(number) else { return null_mut() };
    let p = exchange(place, null_mut());
    // SAFETY: the size is right.
    if p.is_null() { unsafe { zeros(*size) } } else { p }
}
/// What is in this field of a struct with reused memory. If that is nothing, it gets what [`take`] finds first.
#[inline(never)]
fn fill(part: &mut *mut u8, number: usize) -> *mut u8 {
    if part.is_null() {
        *part = take(number);
    }
    *part
}
/// A field for one of these types. Whoever has it has to give back what is in it.
pub(crate) type Part<T> = ManuallyDrop<Option<Reused<T>>>;
/// Lets each of these parts wait in its place.
///
/// # Safety
/// There are as many as places, nobody uses them any more, and each is null or has the size of its place.
#[inline(never)]
pub(crate) unsafe fn give_back(places: &[Spare], parts: *const *mut u8) {
    let mut i = 0;
    while let Some(spare) = places.get(i) {
        // SAFETY: what the caller promises
        unsafe {
            let part = *parts.add(i);
            if !part.is_null() {
                put(spare, part);
            }
        }
        // The compiler would write down all rounds if it knew how many there are.
        i = hidden(i + 1);
    }
}
/// The parts of a decompressor are in two structs, one behind the other, and so are their places. So one call gives back all of them.
impl Drop for Decompressor {
    #[inline(always)]
    fn drop(&mut self) {
        const {
            assert!(Decompressor::PARTS[0] == 0 && Decompressor::PARTS[1] == size_of::<Buffers>());
            let parts = Lanes::NUMBER + 1 - Few::NUMBER;
            assert!(size_of::<Buffers>() + size_of::<EngineParts>() == parts * size_of::<*mut u8>());
        }
        // SAFETY: these are C structs, and each of their fields is the pointer of a box, or null.
        unsafe { give_back(&SPARES[Few::NUMBER..=Lanes::NUMBER], core::ptr::from_mut(self).cast()) }
    }
}
/// Gives the system all memory that waits.
pub(crate) fn free_unused() {
    for spare in &SPARES {
        no_unrolling();
        // SAFETY: this is nobody's memory.
        unsafe { put(spare, null_mut()) }
    }
}
/// Replaces what is in a place by this memory, or by nothing if it is null. What was there goes back to the system.
///
/// # Safety
/// Nobody uses the memory any more, and it has the size of that place.
#[inline(always)]
unsafe fn put(Spare { place, size }: &Spare, p: *mut u8) {
    let last = exchange(place, p);
    if !last.is_null() {
        // SAFETY: whatever was in this place has its size, and nobody else has it now.
        unsafe { free(last, *size) }
    }
}

/// Something that never changes, and that `make` makes out of zeros
pub(crate) trait Constant: Zeroable + Send + Sync + 'static {
    fn make(&mut self);
}

#[cfg(all(
    target_has_atomic = "ptr",
    not(any(
        target_os = "espidf",
        target_os = "nuttx",
        target_os = "zkvm",
        target_arch = "csky",
        all(target_arch = "sparc", target_os = "none")
    ))
))]
mod once {
    use super::*;
    use core::sync::atomic::{AtomicPtr, Ordering::*};

    /// A [`Constant`] that is made when somebody first needs it, once for the whole program
    pub(crate) struct Once<T>(AtomicPtr<T>);
    /// What its users have for themselves
    pub(crate) type Own<T> = PhantomData<T>;
    pub(crate) const fn own<T>() -> Own<T> {
        PhantomData
    }

    impl<T: Constant> Once<T> {
        pub(crate) const fn new() -> Once<T> {
            Once(AtomicPtr::new(null_mut()))
        }

        /// `None` if there is no memory for it
        #[inline(always)]
        pub(crate) fn get<'a>(&'static self, _: &'a mut Own<T>) -> Option<&'a T> {
            self.ready().or_else(|| self.first())
        }
        #[inline(always)]
        fn ready(&'static self) -> Option<&'static T> {
            // SAFETY: only `first` stores something there: values that are complete, stay for ever, and never change.
            // `Acquire` makes everything visible that was written before.
            unsafe { self.0.load(Acquire).as_ref() }
        }

        /// Several threads can get here at the same time, but none waits for another, because that one could be suspended. So
        /// each makes a value, and all take the one that is ready first.
        #[cold]
        #[inline(never)]
        fn first(&'static self) -> Option<&'static T> {
            let mut value = Heap::<T>::new()?;
            value.make();
            let value = ManuallyDrop::new(value).0;
            if !self.store(value.as_ptr()) {
                // Nobody else has seen it.
                drop(Heap(value));
            }
            self.ready()
        }

        /// Stores a value if there is none yet.
        #[cfg(not(all(target_arch = "aarch64", unix, not(target_feature = "lse"))))]
        fn store(&self, value: *mut T) -> bool {
            self.0.compare_exchange(null_mut(), value, Release, Relaxed).is_ok()
        }
        /// For ARM CPUs that may have no instruction for this, `compare_exchange` would bring 1.5 KB of the compiler's own library.
        /// Here, two threads could store theirs at the same moment. Then both values stay: somebody may already use the first.
        #[cfg(all(target_arch = "aarch64", unix, not(target_feature = "lse")))]
        fn store(&self, value: *mut T) -> bool {
            let first = self.0.load(Relaxed).is_null();
            if first {
                self.0.store(value, Release);
            }
            first
        }
    }

    pub(crate) type Place = AtomicPtr<u8>;
    /// Puts something there, and returns what was there.
    #[cfg(any(
        miri,
        not(all(target_arch = "aarch64", target_pointer_width = "64", unix, not(target_feature = "lse")))
    ))]
    #[inline(always)]
    pub(crate) fn exchange(place: &Place, p: *mut u8) -> *mut u8 {
        place.swap(p, AcqRel)
    }
    /// The same instructions as for ARM CPUs of which nobody knows that they have a single one for it. Compilers would call a
    /// function that finds out, and which is much larger. These registers are for pointers with 64 bits.
    #[cfg(all(not(miri), target_arch = "aarch64", target_pointer_width = "64", unix, not(target_feature = "lse")))]
    #[inline(always)]
    pub(crate) fn exchange(place: &Place, p: *mut u8) -> *mut u8 {
        let last;
        // SAFETY: this only changes the pointer. If another thread was there in between, it starts again.
        unsafe {
            core::arch::asm!(
                "2: ldaxr {last}, [{place}]", "stlxr {failed:w}, {p}, [{place}]", "cbnz {failed:w}, 2b",
                place = in(reg) place.as_ptr(), p = in(reg) p, last = out(reg) last, failed = out(reg) _,
                options(nostack, preserves_flags)
            );
        }
        last
    }
}
/// Some of the smallest CPUs don't have the atomic operations for that. There, everybody makes a value of their own, and also where
/// Rust says that they are there, but may call functions for them that not every C library has.
#[cfg(not(all(
    target_has_atomic = "ptr",
    not(any(
        target_os = "espidf",
        target_os = "nuttx",
        target_os = "zkvm",
        target_arch = "csky",
        all(target_arch = "sparc", target_os = "none")
    ))
)))]
mod once {
    use super::*;

    pub(crate) struct Once<T>(PhantomData<T>);
    pub(crate) type Own<T> = Option<Heap<T>>;
    pub(crate) const fn own<T>() -> Own<T> {
        None
    }

    impl<T: Constant> Once<T> {
        pub(crate) const fn new() -> Once<T> {
            Once(PhantomData)
        }
        pub(crate) fn get<'a>(&'static self, own: &'a mut Own<T>) -> Option<&'a T> {
            if own.is_none() {
                let mut value = Heap::<T>::new()?;
                value.make();
                *own = Some(value);
            }
            own.as_deref()
        }
    }

    /// Nothing waits.
    pub(crate) struct Place;
    impl Place {
        pub(crate) const fn new(_: *mut u8) -> Place {
            Place
        }
    }
    pub(crate) fn exchange(_: &Place, p: *mut u8) -> *mut u8 {
        p
    }
}
pub(crate) use once::{Once, Own, own};
use once::{Place, exchange};

#[cfg(test)]
impl<T: Constant> Once<T> {
    pub(crate) fn for_ever(&'static self) -> &'static T {
        self.get(Box::leak(Box::new(own()))).unwrap()
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
/// SIMD vectors, which can be loaded from and stored to arrays of the same size at any address
macro_rules! vectors {
    ($features:literal: $($load:ident $store:ident $v:ty;)*) => {$(
        #[target_feature(enable = $features)]
        #[inline]
        pub(crate) fn $load<A: Plain>(a: &A) -> $v {
            const { assert!(size_of::<A>() == size_of::<$v>()) };
            // SAFETY: the size is right, and any bytes are fine for both types.
            unsafe { core::ptr::from_ref(a).cast::<$v>().read_unaligned() }
        }
        #[target_feature(enable = $features)]
        #[inline]
        pub(crate) fn $store<A: Plain>(a: &mut A, v: $v) {
            const { assert!(size_of::<A>() == size_of::<$v>()) };
            // SAFETY: the size is right, and any bytes are fine for both types.
            unsafe { core::ptr::from_mut(a).cast::<$v>().write_unaligned(v) }
        }
    )*};
}
/// A table that the compiler can't look into. From one that it knows, it makes a copy of each vector, and of each part of
/// one that is needed, and these take more room than the table.
#[inline(always)]
#[allow(dead_code)]
#[allow(clippy::pointers_in_nomem_asm_block)] // Nothing gets read. If it said so, each use would be on its own.
pub(crate) fn table<T>(t: &'static T) -> &'static T {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
    // SAFETY: this assembly code has no instructions, so the pointer stays the same.
    unsafe {
        let mut p: *const T = t;
        core::arch::asm!("/* {0:x} */", inout(reg) p, options(pure, nomem, nostack, preserves_flags));
        &*p
    }
    #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
    t
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod vectors {
    use super::Plain;
    use core::arch::x86_64::*;
    vectors! { "sse2": load128 store128 __m128i; }
    vectors! { "avx": load256 store256 __m256i; }
    vectors! { "avx512f": load512 store512 __m512i; }

    /// A number below 2 to the power of `BITS`, so a place in a table with that many entries, which doesn't have to be checked again
    #[derive(Clone, Copy)]
    pub(crate) struct Index<const BITS: u32>(u32);
    // SAFETY: zero is a valid value, and a copy is as good as the original.
    unsafe impl<const BITS: u32> super::Zeroable for Index<BITS> {
        #[cfg(test)]
        fn spoil(all: &mut [Self], junk: &mut super::Junk) {
            for index in all {
                super::spoil(&mut index.0, junk);
                index.0 >>= 32 - BITS;
            }
        }
    }
    impl<const BITS: u32> Index<BITS> {
        /// The highest bits of 8 numbers
        #[target_feature(enable = "avx2")]
        #[inline]
        pub(crate) fn highest(to: &mut [Self; 8], numbers: __m256i) {
            const { assert!(size_of::<[Self; 8]>() == size_of::<__m256i>()) };
            let numbers = _mm256_srl_epi32(numbers, _mm_cvtsi32_si128(32 - BITS as i32));
            // SAFETY: the size is right, and after the shift, each number is below 2 to the power of `BITS`.
            unsafe { core::ptr::from_mut(to).cast::<__m256i>().write_unaligned(numbers) }
        }
        /// The entry there
        #[inline(always)]
        pub(crate) fn of<T, const N: usize>(self, table: &mut [T; N]) -> &mut T {
            const { assert!(1 << BITS <= N) };
            // SAFETY: only zero and what `highest` makes can be in here, and all of that is below the length.
            unsafe { table.get_unchecked_mut(self.0 as usize) }
        }
    }

    /// Asks for the cache line 4 KB after `a`, if the data `more` that follows `a` goes at least 1 KB further. By themselves, many CPUs
    /// only fetch data ahead up to the end of a page of 4 KB. One line of 128 bytes is enough, as they fetch lines in pairs. If the data
    /// ends earlier, this wouldn't pay: the requests would only hold up those for the first bytes. `HINT` says into which cache.
    #[inline(always)]
    pub(crate) fn fetch_ahead<const HINT: i32>(a: &impl Sized, more: &[impl Sized]) {
        if size_of_val(more) >= 5120 {
            // SAFETY: this reads nothing.
            unsafe { _mm_prefetch::<HINT>(core::ptr::from_ref(a).cast::<i8>().wrapping_add(4096)) }
        }
    }
}
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
mod vectors {
    use super::Plain;
    use core::arch::aarch64::*;
    vectors! { "neon": load128 store128 uint8x16_t; load256 store256 uint8x16x2_t; load128_32 store128_32 uint32x4_t; load128_16 store128_16 uint16x8_t; }
    vectors! { "neon": load64 store64 uint8x8_t; load64_16 store64_16 uint16x4_t; }
    /// Stores number `ROW` of each of the four vectors, side by side.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(crate) fn store_row<const ROW: i32>(a: &mut [u8; 8], v: uint16x8x4_t) {
        // SAFETY: these are 8 bytes, and they can be at any address.
        unsafe { vst4q_lane_u16::<ROW>(a.as_mut_ptr().cast(), v) }
    }
    /// A constant that comes from memory. The compiler makes one that it knows with several instructions.
    #[repr(align(16))]
    pub(crate) struct Fixed128(pub(crate) [u64; 2]);
    impl Fixed128 {
        #[target_feature(enable = "neon")]
        #[inline]
        pub(crate) fn load(&'static self) -> uint64x2_t {
            const { assert!(size_of::<Self>() == 16 && align_of::<Self>() == align_of::<uint64x2_t>()) };
            // SAFETY: size and alignment are right, and any bytes are fine for both types.
            unsafe { core::ptr::from_ref(self).cast::<uint64x2_t>().read_volatile() }
        }
    }

    /// Right before a loop of up to eight instructions over `s`, this lets it begin at a multiple of 32 bytes. A Cortex-A76 fetches 32
    /// bytes of code per cycle from such a place, and a loop across the border takes one cycle more for each round. On Windows, this does
    /// nothing: there, LLVM has to know how long each function is, and stops with an error if the length depends on such a step.
    #[inline(always)]
    #[allow(clippy::pointers_in_nomem_asm_block)] // Nothing gets read. The compiler has the bounds ready before because of them.
    pub(crate) fn short_loop<T>(s: &[T]) {
        let r = s.as_ptr_range();
        #[cfg(any(miri, windows))]
        let _ = r;
        // SAFETY: this only adds up to seven instructions that do nothing.
        #[cfg(not(any(miri, windows)))]
        unsafe {
            core::arch::asm!(".p2align 5 /* {:x} {:x} */", in(reg) r.start, in(reg) r.end, options(nomem, nostack, preserves_flags));
        }
    }

    /// Asks for the cache line 512 bytes after the start of the block `a`, if the data `more` that follows `a` goes that far. If not, it
    /// returns false.
    #[cfg(not(target_vendor = "apple"))]
    #[inline(always)]
    pub(crate) fn fetch_ahead(a: &[u8; 32], more: &[u8]) -> bool {
        let far = more.len() >= 512;
        #[cfg(miri)]
        let _ = a;
        #[cfg(not(miri))]
        if far {
            // SAFETY: this reads nothing. With 32-bit pointers, the upper half of the register can be anything, but asking for data that
            // isn't there does nothing.
            unsafe {
                core::arch::asm!("prfm pldl1keep, [{:x}, 512]", in(reg) a.as_ptr(), options(nostack, preserves_flags, readonly))
            }
        }
        far
    }

    /// A vector that begins with `x` and has zeros after it. It goes there with a store and a load, not with a move between
    /// registers.
    #[cfg(not(target_vendor = "apple"))]
    #[target_feature(enable = "neon")]
    #[inline]
    pub(crate) fn through_memory(x: u32) -> uint32x4_t {
        // SAFETY: this reads a local variable.
        let x = unsafe { core::ptr::from_ref(&x).read_volatile() };
        vsetq_lane_u32::<0>(x, vdupq_n_u32(0))
    }
}
/// In WebAssembly, all vectors have the same type. What takes 64 bits is in the lower half of one.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod vectors {
    use super::Plain;
    use core::arch::wasm32::*;
    vectors! { "simd128": load128 store128 v128; load128_16 store128_16 v128; load128_32 store128_32 v128; }
    #[inline(always)]
    pub(crate) fn load64_16(a: &[u16; 4]) -> v128 {
        // SAFETY: these are 8 bytes, and they can be at any address.
        unsafe { v128_load64_zero(a.as_ptr().cast()) }
    }
    #[inline(always)]
    pub(crate) fn store64<A: Plain>(a: &mut A, v: v128) {
        const { assert!(size_of::<A>() == 8) };
        // SAFETY: these are 8 bytes, and they can be at any address. Any bytes are fine for the type.
        unsafe { v128_store64_lane::<0>(v, core::ptr::from_mut(a).cast()) }
    }
    /// Stores row `ROW` of 8. There are two of them in each vector.
    #[inline(always)]
    pub(crate) fn store_row<const ROW: usize>(a: &mut [u8; 8], rows: [v128; 4]) {
        store64(
            a,
            if ROW.is_multiple_of(2) { rows[ROW / 2] } else { u64x2_shuffle::<1, 1>(rows[ROW / 2], rows[ROW / 2]) },
        );
    }
}
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[allow(unused_imports)]
pub(crate) use vectors::*;

/// Asks for the cache line of `a`. Apple's CPUs know by themselves early enough what they need, so there this does nothing.
#[inline(always)]
pub(crate) fn fetch<T>(a: &T) {
    let a = core::ptr::from_ref(a);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: this reads nothing.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(a.cast());
    }
    #[cfg(all(target_arch = "aarch64", not(target_vendor = "apple"), not(miri)))]
    // SAFETY: this reads nothing. With 32-bit pointers, the upper half of the register can be anything, but asking for data that isn't
    // there does nothing.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{:x}]", in(reg) a, options(nostack, preserves_flags, readonly));
    }
    let _ = a;
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod ends {
    use super::{load512, table};
    use core::arch::x86_64::*;

    /// The last 64 bytes of a slice, or all of it with zeros before them if it is shorter
    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    pub(crate) fn last512(s: &[u8]) -> __m512i {
        let n = s.len().min(64);
        if n == 0 {
            return _mm512_setzero_si512();
        }
        let k = u64::MAX << (64 - n);
        // SAFETY: the load reads only the bytes whose bits are set in `k`, the last n of `s`.
        unsafe { _mm512_maskz_loadu_epi8(k, s.as_ptr().wrapping_add(s.len()).wrapping_sub(64).cast()) }
    }

    /// The numbers from 64 down to 1, and 64 zeros. Each half is one cache line.
    pub(crate) static COUNTDOWN: Countdown = {
        let mut t = [0; 128];
        let mut i = 0;
        while i < 64 {
            t[i] = 64 - i as u8;
            i += 1;
        }
        Countdown(t)
    };
    #[repr(align(64))]
    pub(crate) struct Countdown(pub(crate) [u8; 128]);

    /// The last 256 bytes of a slice, or all of it with zeros before them if it is shorter. No branch depends on the length.
    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    pub(crate) fn last4x512(s: &[u8]) -> [__m512i; 4] {
        let Some(most) = s.len().min(256).checked_sub(1) else { return [_mm512_setzero_si512(); 4] };
        // The number of bytes after each one, up to the end of the slice: 63 down to 0 in the last vector, and 64 more in each
        // before it. The bytes with more than `most` after them are missing.
        let t = table(&COUNTDOWN);
        let more = |after| _mm512_add_epi8(after, _mm512_set1_epi8(t.0[0] as i8));
        let after3 = load512(t.0[1..].first_chunk::<64>().unwrap());
        let after2 = more(after3);
        let after1 = more(after2);
        let start = s.as_ptr().wrapping_add(s.len()).wrapping_sub(256);
        let load = |i: usize, after| {
            let k = _mm512_cmple_epu8_mask(after, _mm512_set1_epi8(most as i8));
            // SAFETY: the load reads only the bytes whose bits are set in `k`. Together, they are the last 256 of `s`, or all.
            unsafe { _mm512_maskz_loadu_epi8(k, start.wrapping_add(64 * i).cast()) }
        };
        [load(0, more(after1)), load(1, after1), load(2, after2), load(3, after3)]
    }

    /// Miri shows here that these loads read nothing outside of the slice.
    #[cfg(test)]
    mod tests {
        use super::super::*;
        use crate::cpu::Avx512;

        simd_fn! {
            Avx512 = "avx512f,avx512bw,avx512vl";
            fn load(s: &[u8]) -> [[u8; 64]; 5] {
                let mut a = [[0; 64]; 5];
                let [x, y, z, w] = last4x512(s);
                for (a, x) in a.iter_mut().zip([x, y, z, w, last512(s)]) {
                    store512(a, x);
                }
                a
            }
        }

        #[test]
        fn any_length() {
            let Some(cpu) = Avx512::get() else { return };
            for len in (0..130).chain(180..330) {
                let s: Box<[u8]> = (0..len).map(|i| i as u8 | 1).collect();
                let last: [u8; 256] = core::array::from_fn(|i| (len + i).checked_sub(256).map_or(0, |i| s[i]));
                let [four @ .., one] = load(cpu, &s);
                assert_eq!(four.as_flattened(), last, "{len}");
                assert_eq!(one, last[192..], "{len}");
            }
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) use ends::*;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU32, Ordering::*};

    static MADE: AtomicU32 = AtomicU32::new(0);
    zeroable! { struct Squares { squares: [u64; 100], } }
    impl Constant for Squares {
        fn make(&mut self) {
            MADE.fetch_add(1, Relaxed);
            for (n, square) in self.squares.iter_mut().enumerate() {
                assert_eq!(*square, 0);
                *square = (n * n) as u64;
            }
        }
    }
    static SQUARES: Once<Squares> = Once::new();

    /// Many threads want it at once. Each gets the right values, whoever makes them, and after that, nobody makes them again.
    #[test]
    fn once() {
        let is_right = |t: &Squares| t.squares.iter().enumerate().all(|(n, &square)| square == (n * n) as u64);
        let check = || assert!((0..3).all(|_| SQUARES.get(&mut own()).is_some_and(is_right)));
        std::thread::scope(|s| (0..8).for_each(|_| _ = s.spawn(check)));
        let made = MADE.load(Relaxed);
        assert!((1..=8).contains(&made));
        check();
        assert_eq!(MADE.load(Relaxed), made);
    }

    /// Small and large structures begin as zeros, at a multiple of 64 bytes, or where a page does.
    #[test]
    fn heap() {
        const MANY: usize = if cfg!(miri) { 1 << 10 } else { 1 << 17 };
        let (small, large) = (Heap::<[u64; 3]>::new().unwrap(), Heap::<[u64; MANY]>::new().unwrap());
        for all in [&small[..], &large[..]] {
            assert_eq!(all.as_ptr().addr() % 64, 0);
            assert!(all.iter().all(|&x| x == 0));
        }
        let mut page = Heap::<[u64; LARGE / 8]>::new().unwrap();
        assert_eq!(page.as_ptr().addr() % 4096, 0);
        assert!(page.iter().step_by(511).all(|&x| x == 0));
        page[LARGE / 8 - 1] = 1;
    }

    zeroable! { pub(crate) struct Numbers { all: [u64; 100], } }

    /// The next one gets the memory as it was left. Many threads take some and let it go all the time, and what one of them has is
    /// its own.
    #[test]
    fn reused() {
        let new = || Reused::<Numbers>::new().unwrap();
        let mut first = new();
        assert_eq!(first.all, [0; 100]);
        first.all = [1; 100];
        assert_eq!(new().all, [0; 100]);
        drop(first);
        assert_eq!(new().all, [1; 100]);
        let work = |thread: u64| {
            for i in 0..if cfg!(miri) { 20 } else { 5000 } {
                let (mut a, mut b) = (new(), Some(new()));
                (a.all, b.as_mut().unwrap().all) = ([thread; 100], [thread + i; 100]);
                if i % 3 == 0 {
                    b = None;
                }
                std::thread::yield_now();
                assert!(a.all == [thread; 100] && b.is_none_or(|b| b.all == [thread + i; 100]));
            }
        };
        std::thread::scope(|s| (0..8).for_each(|thread| _ = s.spawn(move || work(thread << 32))));
    }
}
