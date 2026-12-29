//! Compression as a writer
use super::*;
use crate::Status;
use std::io::{self, ErrorKind, Write};

/// Compresses what is written to it, and writes the result to another writer.
///
/// ```no_run
/// use std::{fs::File, io::Write};
/// use zmash::{CompressWriter, Format};
///
/// let mut packed = CompressWriter::new(6, Format::Gzip, File::create("text.gz")?).unwrap();
/// writeln!(packed, "This is a test.")?;
/// packed.finish()?.sync_all()?;
/// # std::io::Result::Ok(())
/// ```
///
/// The stream only ends with [`finish`](Self::finish). Without that, it looks cut off, because nobody can say whether
/// everything has been written that belongs to it.
///
/// Errors come from the other writer. They lose nothing: the next call goes on where the last one had to stop. The only other
/// one is [`ErrorKind::OutOfMemory`], where the stream can't go on.
///
/// It needs the feature `std`, which is on by default.
pub struct CompressWriter<W> {
    c: StreamCompressor,
    format: Format,
    to: W,
}

impl<W: Write> CompressWriter<W> {
    /// Returns `None` if there is no such level.
    pub fn new(level: u32, format: Format, to: W) -> Option<CompressWriter<W>> {
        Some(CompressWriter { c: StreamCompressor::new(level, format)?, format, to })
    }
    /// Ends the stream, and returns the other writer once everything has been written to it. After that, no more data is
    /// taken.
    pub fn finish(&mut self) -> io::Result<&mut W> {
        self.pass(&mut &[][..], Flush::Finish)?;
        Ok(&mut self.to)
    }
    /// Starts a new stream for another writer, with the same memory, and returns the old one.
    pub fn replace(&mut self, to: W) -> W {
        self.c.reset(self.format);
        core::mem::replace(&mut self.to, to)
    }
    /// The other writer
    pub fn into_inner(self) -> W {
        self.to
    }

    fn pass(&mut self, input: &mut &[u8], flush: Flush) -> io::Result<()> {
        loop {
            let p = self.c.compress(input, &mut [], flush)?;
            *input = &input[p.read..];
            if p.status != Status::NeedsOutput {
                return Ok(());
            }
            match self.to.write(self.c.pending()) {
                Ok(0) => return Err(ErrorKind::WriteZero.into()),
                Ok(n) => self.c.consume(n),
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }
}

impl<W: Write> Write for CompressWriter<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let mut rest = data;
        match self.pass(&mut rest, Flush::None) {
            // If a part of the data has been read, the error will come back in the next call.
            Err(e) if rest.len() == data.len() => Err(e),
            _ => Ok(data.len() - rest.len()),
        }
    }
    /// Makes everything so far come out, like [`Flush::Sync`].
    fn flush(&mut self) -> io::Result<()> {
        self.pass(&mut &[][..], Flush::Sync)?;
        self.to.flush()
    }
}
