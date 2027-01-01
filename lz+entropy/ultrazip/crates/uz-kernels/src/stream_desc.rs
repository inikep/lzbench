//! Generic stream classification and structural event descriptors passed from transforms to models.

use crate::{Error, Result};

/// Dominant structural kind of a compressed segment, which `uz_transforms::scanner` finds. The number
/// is the one written in archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StreamKind {
    /// None of the others.
    Generic = 0,
    /// Text without the marks of the next two.
    Text = 1,
    /// Text with tags, such as XML, HTML or a wiki dump.
    Markup = 2,
    /// Text in delimited columns, or binary records of one length.
    StructuredTable = 3,
    /// Machine code: an ELF or PE file, or bytes full of x86 or ARM64 branches.
    ExecCode = 4,
    /// Pixels: a BMP or PNM file, or bytes that change smoothly.
    Image2D = 5,
    /// Samples: a WAV file, or 16-bit little-endian values that change smoothly.
    AudioPcm = 6,
    /// Bytes that look random: no transform is tried on them.
    HighEntropyRaw = 7,
}

impl StreamKind {
    /// The kind a byte of an archive stands for, `None` when it stands for none.
    pub const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Generic,
            1 => Self::Text,
            2 => Self::Markup,
            3 => Self::StructuredTable,
            4 => Self::ExecCode,
            5 => Self::Image2D,
            6 => Self::AudioPcm,
            7 => Self::HighEntropyRaw,
            _ => return None,
        })
    }
}

/// Generic structural event emitted by transforms without hardcoding domain tokens like `<title>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEvent {
    /// Resets per-document/article local caches using an epoch token or document id.
    DocReset {
        /// Number of the document that starts here.
        doc_id: u32,
    },
    /// Signals a switch to a distinct logical column (e.g., MediaWiki M3/M6, CSV, TSV).
    ColSwitch {
        /// Number of the column that starts here.
        col_id: u8,
    },
    /// Sets the periodic stride in bytes for structured binary tables.
    RecordStride {
        /// Bytes per record, counted from here.
        stride_bytes: u16,
    },
}

/// Offset-indexed structural event attached to a transformed byte stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositionedEvent {
    /// Offset in the *transformed* bytes: the event applies before the byte there is coded.
    pub offset: usize,
    /// What happens there.
    pub event: StreamEvent,
}

/// Metadata describing a transformed segment passed into `Predictor v2` or `SegmentCodec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamDescriptor {
    /// Kind of the segment.
    pub kind: StreamKind,
    /// Transform that made the bytes, 0 for none: see `uz_transforms::dag`.
    pub repr_id: u8,
    /// The bytes are codes of a WRT dictionary, so word contexts and TokenNet apply.
    pub wrt_applied: bool,
    /// The model finds the `DocReset` events in the bytes themselves, see
    /// `uz_transforms::dag::derived_doc_trigger`. `events` must then be empty.
    pub derived_doc_events: bool,
    /// Bytes per record of a binary table.
    pub record_stride: Option<u16>,
    /// Pixels per row of an image.
    pub image_width: Option<u16>,
    /// *Bits* per pixel of an image. A row, rounded up to whole bytes, is the stride when there is
    /// no `record_stride`.
    pub image_bpp: Option<u8>,
    /// Structural events, whose offsets never fall.
    pub events: Vec<PositionedEvent>,
}

impl StreamDescriptor {
    /// Describes bytes as they came: no transform, no layout, no events.
    pub fn generic(kind: StreamKind) -> Self {
        Self {
            kind,
            repr_id: 0,
            wrt_applied: false,
            derived_doc_events: false,
            record_stride: None,
            image_width: None,
            image_bpp: None,
            events: Vec::new(),
        }
    }

    /// Adds an event after the others. They must be in offset order when [`Self::event_cursor`] is
    /// called, not before.
    pub fn push_event(&mut self, offset: usize, event: StreamEvent) {
        self.events.push(PositionedEvent { offset, event });
    }

    /// Borrows an event cursor for sequential consumption in offset order.
    ///
    /// # Errors
    ///
    /// Returns an error if events are out of offset order. Equal offsets retain insertion order.
    pub fn event_cursor(&self) -> Result<EventCursor<'_>> {
        if !self.events.is_sorted_by_key(|event| event.offset) {
            return Err(Error::InvalidInput(
                "stream events must be ordered by offset".into(),
            ));
        }
        Ok(EventCursor {
            remaining: &self.events,
        })
    }
}

/// A forward-only cursor over positioned stream events.
#[derive(Debug, Clone)]
pub struct EventCursor<'a> {
    remaining: &'a [PositionedEvent],
}

impl<'a> EventCursor<'a> {
    /// Returns the next event without advancing.
    #[inline]
    pub fn peek(&self) -> Option<&'a PositionedEvent> {
        self.remaining.first()
    }

    /// Consumes all pending events at or before `offset`, in insertion order.
    /// Work per call is proportional to the number of returned events plus one.
    #[inline]
    pub fn take_through(&mut self, offset: usize) -> &'a [PositionedEvent] {
        let later = self.remaining.iter().position(|event| event.offset > offset);
        let (ready, pending) = self.remaining.split_at(later.unwrap_or(self.remaining.len()));
        self.remaining = pending;
        ready
    }
}

impl<'a> Iterator for EventCursor<'a> {
    type Item = &'a PositionedEvent;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (event, rest) = self.remaining.split_first()?;
        self.remaining = rest;
        Some(event)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.remaining.len();
        (len, Some(len))
    }
}

impl ExactSizeIterator for EventCursor<'_> {}
impl std::iter::FusedIterator for EventCursor<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_is_a_kind_or_refused() {
        let kinds = [
            StreamKind::Generic,
            StreamKind::Text,
            StreamKind::Markup,
            StreamKind::StructuredTable,
            StreamKind::ExecCode,
            StreamKind::Image2D,
            StreamKind::AudioPcm,
            StreamKind::HighEntropyRaw,
        ];
        assert_eq!(kinds.map(|kind| kind as u8), [0, 1, 2, 3, 4, 5, 6, 7]);
        for v in 0..=u8::MAX {
            assert_eq!(StreamKind::from_u8(v), kinds.get(usize::from(v)).copied(), "{v}");
        }
    }

    #[test]
    fn cursor_consumes_same_offset_events_and_handles_gaps() {
        let mut desc = StreamDescriptor::generic(StreamKind::Markup);
        assert!(
            desc.event_cursor()
                .unwrap()
                .take_through(usize::MAX)
                .is_empty()
        );
        desc.push_event(0, StreamEvent::DocReset { doc_id: 1 });
        desc.push_event(8, StreamEvent::ColSwitch { col_id: 2 });
        desc.push_event(8, StreamEvent::RecordStride { stride_bytes: 32 });
        desc.push_event(usize::MAX, StreamEvent::DocReset { doc_id: 3 });

        let mut cursor = desc.event_cursor().unwrap();
        assert_eq!(cursor.len(), 4);
        assert_eq!(cursor.peek(), Some(&desc.events[0]));
        assert_eq!(cursor.take_through(0), &desc.events[..1]);
        assert!(cursor.take_through(7).is_empty());
        assert_eq!(cursor.take_through(8), &desc.events[1..3]);
        assert!(cursor.take_through(8).is_empty());
        assert_eq!(cursor.next(), Some(&desc.events[3]));
        assert_eq!(cursor.next(), None);
        assert_eq!(cursor.peek(), None);

        let mut cursor = desc.event_cursor().unwrap();
        assert_eq!(cursor.take_through(usize::MAX), &desc.events[..]);
        assert_eq!(cursor.peek(), None);
    }

    #[test]
    fn out_of_order_events_are_rejected_by_cursor() {
        let mut desc = StreamDescriptor::generic(StreamKind::Generic);
        desc.push_event(2, StreamEvent::DocReset { doc_id: 1 });
        desc.push_event(1, StreamEvent::DocReset { doc_id: 2 });
        assert!(matches!(desc.event_cursor(), Err(Error::InvalidInput(_))));
    }
}
