//! Ur arm drivers for dexhal.
//!
//! Each arm under [`drivers`] implements `dexhal::math::ArmModel` (generated
//! kinematics, IK and dynamics) and names its manifest variants. Hardware I/O
//! is one implementation shared by every model: [`ur::UrDriver`].

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
extern crate std;

/// Shared readers for the per-arm reference datasets (`test_data.bin`,
/// `dynamics_test_data.bin`).
#[cfg(test)]
#[path = "../../../../dexhal/conformance/datasets.rs"]
pub(crate) mod datasets;

pub mod drivers;
pub mod ur;

// Per-arm re-exports (appended by codegen/scaffold.py).
pub use drivers::ur3e;
#[cfg(feature = "std")]
pub use drivers::ur3e::Ur3eDriver;
pub use drivers::ur3e::{Ur3e, Ur3eVariant};
pub use drivers::ur5;
pub use drivers::ur5::{Ur5, Ur5RobotiqVariant, Ur5Variant};
#[cfg(feature = "std")]
pub use drivers::ur5::{Ur5Driver, Ur5RobotiqDriver};
