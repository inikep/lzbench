//! Decompression as a reader
use super::*;
use std::io::{self, BufRead, Read};

/// Decompresses what comes from another reader.
///
/// ```no_run
/// use std::{fs::File, io::BufReader, io::Read};
/// use zmash::{DecompressReader, Format};
///
/// let mut text = String::new();
/// DecompressReader::new(Format::Gzip, BufReader::new(File::open("text.gz")?)).read_to_string(&mut text)?;
/// # std::io::Result::Ok(())
/// ```
///
/// A gzip file can have several members, one behind the other. This reads all of them, up to the end of the other reader.
/// The other formats end with the first stream, and nothing behind that is taken from the other reader.
///
/// It needs the feature `std`, which is on by default.
pub struct DecompressReader<R> {
    d: StreamDecompressor,
    format: Format,
    from: R,
}

impl<R: BufRead> DecompressReader<R> {
    /// This doesn't allocate anything yet.
    pub fn new(format: Format, from: R) -> DecompressReader<R> {
        DecompressReader { d: StreamDecompressor::new(format), format, from }
    }
    /// Goes on with the start of another reader, with the same memory, and returns the old one.
    pub fn replace(&mut self, from: R) -> R {
        self.d.reset(self.format);
        core::mem::replace(&mut self.from, from)
    }
    /// The other reader. After the end of a zlib or raw stream, it is right behind that.
    pub fn into_inner(self) -> R {
        self.from
    }
}

/// The next input for the decompressor, which has handed out everything, or `None` at the end.
fn next<'a, R: BufRead>(d: &mut StreamDecompressor, format: Format, from: &'a mut R) -> io::Result<Option<&'a [u8]>> {
    let has_ended = d.result().is_ok();
    if has_ended {
        if format != Format::Gzip {
            return Ok(None);
        }
        // Tapes and disks only have room for whole blocks, so there can be zeros behind the last member.
        loop {
            let input = from.fill_buf()?;
            let zeros = input.iter().take_while(|&&b| b == 0).count();
            if input.is_empty() {
                return Ok(None);
            } else if zeros < input.len() {
                from.consume(zeros);
                break;
            }
            from.consume(zeros);
        }
        d.reset(format);
    }
    let input = from.fill_buf()?;
    if input.is_empty() {
        d.result()?;
    }
    Ok(Some(input))
}

impl<R: BufRead> BufRead for DecompressReader<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        // Nobody should have to wait for more input as long as there is output.
        let _ = self.d.decompress(&[], &mut [])?;
        while self.d.pending().is_empty()
            && let Some(input) = next(&mut self.d, self.format, &mut self.from)?
        {
            let read = self.d.decompress(input, &mut [])?.read;
            self.from.consume(read);
        }
        Ok(self.d.pending())
    }
    fn consume(&mut self, amount: usize) {
        self.d.consume(amount);
    }
}

impl<R: BufRead> Read for DecompressReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let mut written = self.d.decompress(&[], buffer)?.written;
        while written == 0
            && !buffer.is_empty()
            && let Some(input) = next(&mut self.d, self.format, &mut self.from)?
        {
            let p = self.d.decompress(input, buffer)?;
            self.from.consume(p.read);
            written = p.written;
        }
        Ok(written)
    }
}
