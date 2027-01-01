//! Unified Word Replacement Transform (WRT) supporting CM alpha and LZ rev-suffix modes.
//!
//! One enum fronts both legacy engines:
//! * `CmAlpha` wraps the word-dictionary transform in [`crate::c_wrt`].
//! * `LzRevSuffix` and `FastBwt` wrap the predictive-case transform in
//!   [`crate::repr::pred_wrt`] with two different settings.
//!
//! Every encode is verified by decoding it again before it is returned, so a caller can never
//! receive a transformed buffer that does not restore the original bytes.

use crate::c_wrt;
use crate::repr::pred_wrt;
use uz_kernels::{Error, Result};
#[cfg(feature = "encode")]
use uz_kernels::Tier;

/// Which WRT flavour to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrtProfile {
    /// Word dictionary with alphabetical ordering, tuned for context-mixing coders.
    CmAlpha,
    /// Predictive case plus implicit spaces, the setting used by the LZ tiers.
    LzRevSuffix,
    /// Cheaper predictive case that keeps spaces explicit, friendly to block sorting.
    FastBwt,
}

impl WrtProfile {
    /// Stable one-byte identifier (never zero) for storing the choice in a header.
    pub const fn id(self) -> u8 {
        match self {
            WrtProfile::CmAlpha => 1,
            WrtProfile::LzRevSuffix => 2,
            WrtProfile::FastBwt => 3,
        }
    }

    /// Inverse of [`WrtProfile::id`]. Returns `None` for unknown identifiers.
    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(WrtProfile::CmAlpha),
            2 => Some(WrtProfile::LzRevSuffix),
            3 => Some(WrtProfile::FastBwt),
            _ => None,
        }
    }

    /// Default profile for a tier: LZ for Turbo, block sorting for Balanced, CM above that.
    #[cfg(feature = "encode")]
    pub const fn recommended_for(tier: Tier) -> Self {
        match tier {
            Tier::Turbo => WrtProfile::LzRevSuffix,
            Tier::Balanced => WrtProfile::FastBwt,
            _ => WrtProfile::CmAlpha,
        }
    }

    /// The `pred_wrt` configuration of a predictive profile, `None` for `CmAlpha`.
    #[cfg(feature = "encode")]
    pub(crate) fn pred_wrt_config(self) -> Option<pred_wrt::Config> {
        match self {
            WrtProfile::CmAlpha => None,
            WrtProfile::LzRevSuffix | WrtProfile::FastBwt => Some(self.pred_config()),
        }
    }

    #[cfg(feature = "encode")]
    fn pred_config(self) -> pred_wrt::Config {
        match self {
            WrtProfile::LzRevSuffix => pred_wrt::Config {
                pred_case: true,
                sentence_flip: true,
                implicit_space: true,
                multilingual: true,
                sort_mode: 2,
                ..Default::default()
            },
            _ => pred_wrt::Config {
                pred_case: true,
                sentence_flip: true,
                implicit_space: false,
                multilingual: true,
                sort_mode: 1,
                ..Default::default()
            },
        }
    }

    /// Transforms `input`. Returns `None` when the profile does not apply (for example the
    /// input is too small or not word-like) or when the self-check fails.
    #[cfg(feature = "encode")]
    pub fn encode(self, input: &[u8]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let ok = match self {
            WrtProfile::CmAlpha => {
                c_wrt::wrt_encode(input, &mut out) && c_wrt::wrt_decodes_to(&out, input)
            }
            WrtProfile::LzRevSuffix | WrtProfile::FastBwt => {
                pred_wrt::encode(input, &mut out, &self.pred_config())
                    && pred_wrt::decodes_to(&out, input)
            }
        };
        ok.then_some(out)
    }

    /// Owned variant: on success returns the transformed bytes; otherwise hands the untouched
    /// input back so the caller keeps its buffer without a copy.
    #[cfg(feature = "encode")]
    pub fn encode_owned(self, input: Vec<u8>) -> std::result::Result<Vec<u8>, Vec<u8>> {
        match self.encode(&input) {
            Some(out) => Ok(out),
            None => Err(input),
        }
    }

    /// Restores the original bytes. Fails with a corrupt-stream error on malformed data.
    pub fn decode(self, data: &[u8]) -> Result<Vec<u8>> {
        self.decode_bounded(data, usize::MAX)
    }

    /// [`WrtProfile::decode`] for at most `max_out` bytes: a stream that gives more is refused.
    pub fn decode_bounded(self, data: &[u8], max_out: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let ok = match self {
            WrtProfile::CmAlpha => c_wrt::wrt_decode_bounded(data, &mut out, max_out),
            WrtProfile::LzRevSuffix | WrtProfile::FastBwt => {
                pred_wrt::decode_bounded(data, &mut out, max_out)
            }
        };
        if ok {
            Ok(out)
        } else {
            Err(Error::CorruptStream(format!("{self:?} WRT decode failed")))
        }
    }

    /// Owned variant of [`WrtProfile::decode`]; the input buffer is released as soon as the
    /// output exists.
    pub fn decode_owned(self, data: Vec<u8>) -> Result<Vec<u8>> {
        self.decode(&data)
    }

    /// Owned variant of [`WrtProfile::decode_bounded`].
    pub fn decode_owned_bounded(self, data: Vec<u8>, max_out: usize) -> Result<Vec<u8>> {
        self.decode_bounded(&data, max_out)
    }

    /// True when `input` survives an encode/decode round trip with this profile.
    #[cfg(feature = "encode")]
    pub fn roundtrip_ok(self, input: &[u8]) -> bool {
        match self.encode(input) {
            Some(enc) => self.decode(&enc).is_ok_and(|d| d == input),
            None => false,
        }
    }
}

#[cfg(all(test, feature = "encode"))]
pub(crate) mod test_data {
    /// Deterministic prose-like text: a Zipf-skewed vocabulary of about 1500 made-up words,
    /// capitalised sentence starts, and periodic line breaks.
    pub(crate) fn english(len: usize) -> Vec<u8> {
        const SYLLABLES: [&str; 16] = [
            "ka", "lo", "mi", "ra", "te", "su", "no", "vi", "pa", "de", "ru", "ba", "li", "mo", "ta", "ne",
        ];
        let word_of = |id: u32| -> String {
            let mut s = String::new();
            let mut v = id + 7;
            for _ in 0..(2 + id % 3) {
                s.push_str(SYLLABLES[(v % 16) as usize]);
                v = v / 16 + id.wrapping_mul(3);
            }
            if id.is_multiple_of(5) {
                s.push_str("ing");
            }
            s
        };
        let mut seed = 12345u32;
        let mut s = String::new();
        let mut start = true;
        let mut since_break = 0usize;
        while s.len() < len {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let r = (seed >> 8) % 1500;
            let id = r * r / 1500;
            let w = word_of(id);
            if start {
                let mut c = w.chars();
                if let Some(first) = c.next() {
                    s.extend(first.to_uppercase());
                }
                s.push_str(c.as_str());
            } else {
                s.push_str(&w);
            }
            start = (seed >> 4).is_multiple_of(9);
            s.push_str(if start { ". " } else { " " });
            since_break += 1;
            if since_break >= 12 {
                s.push('\n');
                since_break = 0;
            }
        }
        s.into_bytes()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "encode")]
    use super::test_data::english;
    use super::*;

    const ALL: [WrtProfile; 3] = [WrtProfile::CmAlpha, WrtProfile::LzRevSuffix, WrtProfile::FastBwt];

    #[cfg(feature = "encode")]
    #[test]
    fn all_profiles_roundtrip_on_english() {
        let text = english(60_000);
        for p in ALL {
            let enc = p.encode(&text).unwrap_or_else(|| panic!("{p:?} should apply"));
            assert_eq!(p.decode(&enc).unwrap(), text, "{p:?}");
            assert!(p.roundtrip_ok(&text));
        }
    }

    #[cfg(feature = "encode")]
    #[test]
    fn tiny_or_binary_input_is_declined_and_returned_intact() {
        for p in ALL {
            assert!(p.encode(b"short").is_none());
            let data = vec![0u8, 1, 2, 3, 255, 254, 253];
            let back = p.encode_owned(data.clone()).unwrap_err();
            assert_eq!(back, data);
        }
    }

    #[test]
    fn corrupt_streams_report_errors() {
        for p in ALL {
            assert!(p.decode(&[]).is_err());
            assert!(p.decode_owned(vec![0xFF; 64]).is_err());
        }
    }

    #[test]
    fn ids_roundtrip() {
        for p in ALL {
            assert_eq!(WrtProfile::from_id(p.id()), Some(p));
        }
        assert_eq!(WrtProfile::from_id(0), None);
    }

    #[cfg(feature = "encode")]
    #[test]
    fn tier_mapping() {
        assert_eq!(WrtProfile::recommended_for(Tier::Turbo), WrtProfile::LzRevSuffix);
        assert_eq!(WrtProfile::recommended_for(Tier::Balanced), WrtProfile::FastBwt);
        assert_eq!(WrtProfile::recommended_for(Tier::Hutter1T), WrtProfile::CmAlpha);
    }
}
