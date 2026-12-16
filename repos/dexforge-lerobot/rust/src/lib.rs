//! Lerobot arm models and drivers for dexhal.
//!
//! [`so101`] implements `dexhal::math::ArmModel` (generated kinematics and dynamics, numeric IK)
//! and `dexhal::math::ArmDriver` (hardware I/O) for the five-joint SO-ARM101.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
extern crate std;

/// Shared readers for the per-arm reference datasets (`test_data.bin`,
/// `dynamics_test_data.bin`).
#[cfg(test)]
#[path = "../../../../dexhal/conformance/datasets.rs"]
pub(crate) mod datasets;

pub mod so101;

// Per-arm re-exports.
pub use so101::{So101, So101Driver};
