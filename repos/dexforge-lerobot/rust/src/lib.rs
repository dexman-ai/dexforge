//! Lerobot arm models and drivers for dexhal.
//!
//! [`so101`] implements `dexhal::math::ArmModel` (generated kinematics and dynamics, numeric IK)
//! and `dexhal::math::ArmDriver` (hardware I/O) for the five-joint SO-ARM101.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
extern crate std;

pub mod so101;

// Per-arm re-exports.
pub use so101::{So101, So101Driver};
