//! Shared code of the correctness harness (Spec §11). Each test file includes
//! it with `mod common;`, so items one file does not use are not dead code.
#![allow(dead_code)]

pub mod fixtures;
pub mod compare;
pub mod deviation;
pub mod harness;
pub mod report;
