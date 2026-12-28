//! Inputs of up to 4 KB with up to 16 KB in front of them, where whatever has to be done once per input costs as much as the data
//! itself.
//!
//! Each becomes one block. [`find`] looks for matches and chooses among them.
mod find;

pub(super) use find::{Finder, LIMIT, MOST};
