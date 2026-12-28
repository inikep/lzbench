//! The loop that runs the lanes on x86-64 CPUs with BMI2. It is in assembly because compilers run out of registers here,
//! which makes it up to twice as slow.
use super::lanes::{LANES, State};
use super::step_bits::STEP_MAX;
use super::store::{GROUP, PARTS, SIZE, STRIDE, Store};
use super::tables::*;
use crate::common::part;
pub(super) use crate::cpu::Avx2 as Cpu;
use crate::cpu::hidden;
use core::arch::asm;
use core::mem::offset_of;
use core::ptr::{from_mut, from_ref};

/// The position of lane k (address * 8 + bit) goes into register p. That of the last lane is rdi, so it isn't needed any more then.
macro_rules! enter {
    ($k:literal $p:literal $p32:literal) => {
        concat!("mov ", $p32, ", [rdi + 4*", $k, "]\n", "add ", $p, ", rcx\n")
    };
}
/// One step. rax, rbx and rcx are temporary.
macro_rules! step {
    ($k:literal $p:literal $p32:literal) => {
        concat!(
            "shrx rax, ",
            $p,
            ", rsi\n", // the byte. Shifts only look at the lowest 6 bits: those of rsi are 3,
            "andn rcx, rsp, ",
            $p,
            "\n", // and those of rsp are 56, which leaves the bit in the byte.
            "shrx rax, [rax], rcx\n",
            "mov ecx, eax\n",
            "and ecx, {mask}\n",
            "mov ecx, [rsi - 3 + 4*rcx]\n",
            "shrx rax, rax, rcx\n",
            "mov rbx, [rsp + 24 + 8*",
            $k,
            "]\n",
            "mov [rbx + rdx], ecx\n",
            "mov [rbx + rdx + {rest}], eax\n",
            "and ecx, {row}\n",
            "mov cl, al\n",
            "movzx ecx, byte ptr [rsi - 3 + {step_bits} + rcx]\n",
            "add ",
            $p,
            ", rcx\n",
        )
    };
}
macro_rules! leave {
    ($k:literal $p:literal $p32:literal) => {
        concat!("sub ", $p, ", rcx\n", "mov [rax + 4*", $k, "], ", $p32, "\n")
    };
}
macro_rules! lanes {
    ($($k:literal $p:literal $p32:literal)*) => {
        /// Takes `n` steps in every lane, whose positions are bits of `input`. Sets their `pos`, but not `step`. Returns which
        /// lanes are stuck: those whose last step used no bits.
        ///
        /// # Safety
        /// - The CPU has BMI1 and BMI2.
        /// - `n` isn't 0, and there is room for `n` more records in all lanes.
        /// - Eight bytes of the input can be read at every position where a lane can start a step, if each step moves it by up to
        ///   [`STEP_MAX`] bits. `input` is a multiple of 8, the address of the first byte * 8.
        #[inline(never)]
        unsafe fn run(t: &Large, input: u64, lanes: &mut State, store: &mut Store, n: usize) -> u32 {
            const {
                assert!([$($k),*].len() == LANES);
                assert!(align_of::<Large>() >= 64 && offset_of!(Large, litlen) == 0);
                assert!(offset_of!(State, pos) == 0);
            }
            // Everything has 64 bits, also where pointers have 32: the upper halves of these registers would be undefined otherwise.
            let mut stuck = -((n * 4) as i64);
            let end = from_mut(&mut store.numbers).expose_provenance() + 4 * n;
            // SAFETY: it reads the input and writes records where the caller allows it, because `StepBits` has no larger number than
            // `STEP_MAX`. At the end, it reads the last of these records. An index of `litlen` has 12 bits and one of `step_bits` 13,
            // so they can't leave the tables. rbx, rbp and rsp get their old values back, and the other registers that it changes
            // are operands.
            unsafe {
                asm!(
                    "push rbx",
                    "push rbp",
                    "mov rbx, rsp",
                    "and rsp, -64",
                    "sub rsp, 32",
                    // The addresses behind the last entries of all lanes, from the last lane on
                    "mov r8d, 4*{last}",
                    "2:",
                    "mov r9d, [rdi + r8 + {steps}]",
                    "lea r9, [rax + 4*r9]",
                    "push r9",
                    "sub r8d, 4",
                    "jns 2b",
                    "push rbx",
                    "push rcx",
                    "push rdi",
                    $(enter!($k $p $p32),)*
                    ".p2align 4",
                    "2:",
                    $(step!($k $p $p32),)*
                    "add rdx, 4",
                    "jnz 2b",
                    "mov rax, [rsp]",
                    "mov rcx, [rsp + 8]",
                    $(leave!($k $p $p32),)*
                    // Now rdx is 0. It gets a bit for each lane.
                    "mov eax, {last}",
                    "3:",
                    "mov rbx, [rsp + 24 + 8*rax]",
                    "mov ecx, [rbx - 4]",
                    "and ecx, {row}",
                    "mov cl, [rbx - 4 + {rest}]",
                    "cmp byte ptr [rsi - 3 + {step_bits} + rcx], 1",
                    "adc edx, edx",
                    "dec eax",
                    "jns 3b",
                    "mov rsp, [rsp + 16]",
                    "pop rbp",
                    "pop rbx",
                    inout("rsi") from_ref(t).expose_provenance() as u64 + 3 => _,
                    inout("rdx") stuck,
                    inout("rdi") from_mut(lanes).expose_provenance() as u64 => _,
                    inout("rax") end as u64 => _,
                    inout("rcx") input => _,
                    out("r8") _, out("r9") _, out("r10") _, out("r11") _,
                    out("r12") _, out("r13") _, out("r14") _, out("r15") _,
                    mask = const (1 << LITLEN_BITS) - 1,
                    row = const ROW,
                    step_bits = const offset_of!(Large, step_bits),
                    steps = const offset_of!(State, step),
                    rest = const 4 * STRIDE,
                    last = const LANES - 1,
                );
            }
            stuck as u32
        }
    };
}
lanes!(0 "r8" "r8d" 1 "r9" "r9d" 2 "r10" "r10d" 3 "r11" "r11d" 4 "r12" "r12d" 5 "r13" "r13d" 6 "r14" "r14d" 7 "r15" "r15d" 8 "rbp" "ebp" 9 "rdi" "edi");

/// This loop doesn't need a copy of the input.
pub(super) type Window = [u8; 0];

/// The loop, for an input that it can read
pub(super) struct Loop<'a> {
    pub(super) cpu: Cpu,
    /// Not for other modules: the loop relies on its length.
    input: &'a [u8],
    /// The last bit where a step may start
    last: u32,
}

impl<'a> Loop<'a> {
    pub(super) const WORKS: bool = !cfg!(zmash_narrow);

    /// Something that only exists if the CPU can run the loop. Miri can't run assembly.
    #[inline(always)]
    pub(super) fn cpu() -> Option<Cpu> {
        if cfg!(miri) { None } else { Cpu::get() }
    }

    /// Steps start up to bit `last` of the input, and read 8 bytes there.
    pub(super) fn new(cpu: Cpu, input: &'a [u8], last: u32, _: &mut Window) -> Option<Loop<'a>> {
        let input = part(input, ..last as usize / 8 + 8);
        // Bit addresses have to fit in 64 bits.
        (input.as_ptr().addr() as u64 >> 60 == 0).then_some(Loop { cpu, input, last })
    }

    pub(super) fn input(&self) -> &'a [u8] {
        self.input
    }
}

/// The last position of all lanes, and how many more records all of them have room for. This looks at one lane after the other, because a
/// load of several numbers would have to wait until all of them have got from the store buffer to the cache.
#[inline(always)]
fn largest(lanes: &State) -> (u32, u32) {
    // (The compiler would unroll the loop if it knew how often it runs, and then load several numbers at once.)
    let (mut pos, mut room, mut left) = (0, u32::MAX, hidden((1u32 << LANES) - 1));
    while left != 0 {
        let k = left.trailing_zeros() as usize % 16;
        // (No record is outside of the store, whatever `begin` says.)
        let end = (lanes.begin[k] + lanes.room).min((SIZE - (PARTS - 1) * STRIDE - GROUP) as u32);
        (pos, room) = (pos.max(lanes.pos[k]), room.min(end.saturating_sub(lanes.step[k])));
        left &= left - 1;
    }
    (pos, room)
}

lanes_fn! {
    /// Takes up to `n` steps in every lane, as many as there is room and input for, and writes their records. Returns how many:
    /// a multiple of 8. A lane that comes to a step that the tables can't resolve stays there, and writes the same record again
    /// and again. The other number says which lanes are stuck like that, as bits.
    pub(super) fn take_steps(steps: &Loop, t: &Tables, lanes: &mut State, store: &mut Store, n: u32) -> (u32, u32) {
        let (pos, room) = largest(lanes);
        let input_for = steps.last.checked_sub(pos).map_or(0, |left| left / STEP_MAX + 1);
        let n = n.min(input_for).min(room) & !7;
        if n == 0 {
            return (0, 0);
        }
        let input = steps.input.as_ptr().expose_provenance() as u64 * 8;
        // SAFETY: `Loop::new` has checked the CPU, and that bit addresses can't overflow. The rest has just been checked.
        let stuck = unsafe { run(t, input, lanes, store, n as usize) };
        for step in &mut lanes.step {
            *step += n;
        }
        (n, stuck)
    }
}
