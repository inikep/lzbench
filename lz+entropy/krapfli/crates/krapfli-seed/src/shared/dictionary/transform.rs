// SPDX-License-Identifier: MIT
//! Borrowed word transformations. No transformed dictionary is materialized.

pub(crate) const SCRATCH_BYTES: usize = 2 * 255 + 31;

/// Validated operation inputs. Prefix/suffix and word bytes remain borrowed.
///
/// The serialized-dictionary paths apply transforms through this; the
/// built-in path uses [`apply_builtin`], which tests compare against it.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Transform<'a> {
    pub(crate) prefix: &'a [u8],
    pub(crate) operation: u8,
    pub(crate) suffix: &'a [u8],
}







#[cfg(test)]
impl Transform<'_> {
    /// The grammar bounds words by 31 and stringlets by 255 bytes. Two guard
    /// bytes within the unused suffix area preserve the format's casing behavior on incomplete byte sequences.
    pub(crate) fn apply(self, word: &[u8], scratch: &mut [u8; SCRATCH_BYTES]) -> usize {
        let body = match self.operation {
            0..=9 => &word[..word.len().saturating_sub(usize::from(self.operation))],
            12..=20 => &word[usize::from(self.operation - 11).min(word.len())..],
            _ => word,
        };
        let start = self.prefix.len();
        let end = start + body.len();
        scratch[..start].copy_from_slice(self.prefix);
        scratch[start..end].copy_from_slice(body);
        if self.operation == 10 || self.operation == 11 {
            ferment(&mut scratch[start..], body.len(), self.operation == 11);
        }
        scratch[end..end + self.suffix.len()].copy_from_slice(self.suffix);
        end + self.suffix.len()
    }
}

#[cfg(test)]
fn ferment(bytes: &mut [u8], length: usize, all: bool) {
    let mut position = 0;
    while position < length {
        let byte = bytes[position];
        let step = if byte < 0xc0 {
            if byte.is_ascii_lowercase() {
                bytes[position] ^= 32;
            }
            1
        } else if byte < 0xe0 {
            bytes[position + 1] ^= 32;
            2
        } else {
            bytes[position + 2] ^= 5;
            3
        };
        position += step;
        if !all {
            break;
        }
    }
}


