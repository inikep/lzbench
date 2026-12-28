//! Generic stream classification and structural event descriptors passed from transforms to models.

use crate::{Error, Result};

/// Dominant structural kind of a compressed segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StreamKind {
    Generic = 0,
    Text = 1,
    Markup = 2,
    StructuredTable = 3,
    ExecCode = 4,
    Image2D = 5,
    AudioPcm = 6,
    HighEntropyRaw = 7,
}

/// Generic structural event emitted by transforms without hardcoding domain tokens like `<title>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEvent {
    /// Resets per-document/article local caches using an epoch token or document id.
    DocReset { doc_id: u32 },
    /// Signals a switch to a distinct logical column (e.g., MediaWiki M3/M6, CSV, TSV).
    ColSwitch { col_id: u8 },
    /// Sets the periodic stride in bytes for structured binary tables.
    RecordStride { stride_bytes: u16 },
}

/// Offset-indexed structural event attached to a transformed byte stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositionedEvent {
    pub offset: usize,
    pub event: StreamEvent,
}

/// Metadata describing a transformed segment passed into `Predictor v2` or `SegmentCodec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamDescriptor {
    pub kind: StreamKind,
    pub repr_id: u8,
    pub wrt_applied: bool,
    pub derived_doc_events: bool,
    pub record_stride: Option<u16>,
    pub image_width: Option<u16>,
    pub image_bpp: Option<u8>,
    pub events: Vec<PositionedEvent>,
}

impl StreamDescriptor {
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
        let count = self
            .remaining
            .iter()
            .take_while(|event| event.offset <= offset)
            .count();
        let (ready, pending) = self.remaining.split_at(count);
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
    }

    #[test]
    fn out_of_order_events_are_rejected_by_cursor() {
        let mut desc = StreamDescriptor::generic(StreamKind::Generic);
        desc.push_event(2, StreamEvent::DocReset { doc_id: 1 });
        desc.push_event(1, StreamEvent::DocReset { doc_id: 2 });
        assert!(matches!(desc.event_cursor(), Err(Error::InvalidInput(_))));
    }
}
