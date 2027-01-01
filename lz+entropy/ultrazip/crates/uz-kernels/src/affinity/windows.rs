use std::ffi::c_void;

use super::{Mask, Topology};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

// SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX for RelationProcessorCore with one group mask.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Core {
    relationship: u32,
    size: u32,
    flags: u8,
    efficiency: u8,
    reserved: [u8; 20],
    groups: u16,
    affinity: GroupAffinity,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetActiveProcessorGroupCount() -> u16;
    fn GetLogicalProcessorInformationEx(relation: u32, buffer: *mut Core, length: *mut u32) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn GetCurrentThread() -> *mut c_void;
    fn GetProcessAffinityMask(process: *mut c_void, process_mask: *mut usize, system_mask: *mut usize)
    -> i32;
    fn GetThreadGroupAffinity(thread: *mut c_void, affinity: *mut GroupAffinity) -> i32;
    fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
}

pub(super) fn detect() -> Option<Topology> {
    const PROCESSOR_CORE: u32 = 0;
    // At most one physical core per bit in a single processor group. Reject other layouts.
    let mut buffer = [Core::default(); 64];
    let mut bytes = size_of_val(&buffer) as u32;
    // SAFETY: The aligned buffer is writable for exactly the given byte count. Its fields
    // accept every bit pattern. Both calls are synchronous and retain no pointer.
    unsafe {
        if GetActiveProcessorGroupCount() != 1
            || GetLogicalProcessorInformationEx(PROCESSOR_CORE, buffer.as_mut_ptr(), &mut bytes) == 0
        {
            return None;
        }
    }
    if !(bytes as usize).is_multiple_of(size_of::<Core>()) {
        return None;
    }
    let cores = buffer.get(..bytes as usize / size_of::<Core>())?;
    let best = cores.iter().map(|core| core.efficiency).max()?;
    let (mut online, mut performance, mut physical) = (0, 0, 0);
    for core in cores {
        let mask = core.affinity.mask as u64;
        if core.size as usize != size_of::<Core>()
            || core.relationship != PROCESSOR_CORE
            || core.groups != 1
            || core.affinity.group != 0
            || mask == 0
            || mask & online != 0
        {
            return None;
        }
        online |= mask;
        if core.efficiency == best {
            performance |= mask;
            physical |= mask & mask.wrapping_neg();
        }
    }
    #[cfg(test)]
    eprintln!(
        "{} physical cores, {} in highest class",
        cores.len(),
        cores.iter().filter(|c| c.efficiency == best).count()
    );
    Some(Topology::hybrid([online], [performance])?.with_physical([physical]))
}

pub(super) fn current() -> Option<Mask> {
    let (mut process, mut system) = (0, 0);
    let mut thread = GroupAffinity::default();
    // SAFETY: Current pseudo-handles are valid and all out-pointers refer to writable storage.
    unsafe {
        if GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) == 0
            || process != system
            || GetThreadGroupAffinity(GetCurrentThread(), &mut thread) == 0
            || thread.group != 0
        {
            return None;
        }
    }
    Some([thread.mask as u64])
}

pub(super) fn replace(expected: &Mask, new: &Mask) -> bool {
    if current().as_ref() != Some(expected) {
        return false;
    }
    // SAFETY: This changes only the calling thread. The OS validates the mask and returns
    // its actual previous value, so a change racing the check can be undone immediately.
    unsafe {
        let thread = GetCurrentThread();
        let previous = SetThreadAffinityMask(thread, new[0] as usize);
        if previous == 0 {
            return false;
        }
        if previous as u64 != expected[0] {
            SetThreadAffinityMask(thread, previous);
            return false;
        }
    }
    true
}
