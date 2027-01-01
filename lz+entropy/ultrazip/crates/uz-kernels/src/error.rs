//! Crate-wide error and result types.

use std::fmt;

/// `std::result::Result` with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// What went wrong, in the four categories a caller treats differently.
#[derive(Debug)]
pub enum Error {
    /// Underlying I/O failure.
    Io(std::io::Error),
    /// Caller supplied invalid parameters or data.
    InvalidInput(String),
    /// Compressed stream is truncated, malformed, or fails an integrity check.
    CorruptStream(String),
    /// Stream uses a feature, version, or mode this build does not support.
    Unsupported(String),
}

impl Error {
    /// A stream that is truncated, malformed or fails a check.
    #[cold]
    pub fn corrupt(msg: impl Into<String>) -> Self {
        Self::CorruptStream(msg.into())
    }

    /// A parameter or an input the caller has to change.
    #[cold]
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Error::CorruptStream(m) => write!(f, "corrupt stream: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// Legacy `String` errors are decode-path failures in practice.
impl From<String> for Error {
    fn from(m: String) -> Self {
        Error::CorruptStream(m)
    }
}

impl From<&str> for Error {
    fn from(m: &str) -> Self {
        Error::CorruptStream(m.to_owned())
    }
}

impl From<Error> for String {
    fn from(e: Error) -> Self {
        e.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn string_roundtrip_and_source() {
        let e: Error = "bad header".into();
        assert!(matches!(e, Error::CorruptStream(_)));
        let s: String = e.into();
        assert_eq!(s, "corrupt stream: bad header");

        let io = Error::from(std::io::Error::other("disk"));
        assert!(std::error::Error::source(&io).is_some());
        assert!(io.to_string().contains("disk"));
    }

    #[test]
    fn constructors_take_borrowed_and_owned_text() {
        let corrupt = [Error::corrupt("block 3"), Error::corrupt(format!("block {}", 3))];
        for e in corrupt {
            assert!(matches!(e, Error::CorruptStream(m) if m == "block 3"));
        }
        let invalid = [Error::invalid("level 12"), Error::invalid(format!("level {}", 12))];
        for e in invalid {
            assert!(matches!(e, Error::InvalidInput(m) if m == "level 12"));
        }
    }
}
