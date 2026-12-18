//! Driver implementation shared by every UR model of this crate (spec.md
//! part A). The model modules under [`crate::drivers`] only supply the
//! kinematics ([`dexhal::math::ArmModel`]) and the variant manifests; the
//! register contract, the URScript programs, the RTDE / Dashboard clients
//! and the [`UrDriver`] are common.

pub mod convert;
pub mod registers;
pub mod vendor;

#[cfg(feature = "std")]
pub mod dashboard;
#[cfg(feature = "std")]
pub mod driver;
#[cfg(feature = "plugin")]
pub mod plugin;
#[cfg(feature = "std")]
pub mod primary;
#[cfg(feature = "std")]
pub mod rtde;
#[cfg(feature = "std")]
pub mod script;

#[cfg(feature = "std")]
pub use driver::{UrDriver, UrOptions};

use dexhal::math::{ArmManifest, ArmModel, ManifestError};

/// Degrees of freedom of every UR arm.
pub const DOF: usize = 6;

/// A UR variant: kinematic model plus manifest (dexhal keys followed by the
/// `ur:` section).
pub trait UrVariant<const MAX: usize>: 'static {
    type Arm: ArmModel<DOF, MAX> + 'static;
    const MANIFEST: &'static str;
    /// Primary interface ConfigurationData robot type and subtype.
    const ROBOT_TYPE: (i32, i32);
}

/// Why a variant manifest did not parse, or the options do not fit it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InitError {
    Manifest(ManifestError),
    Vendor(vendor::VendorError),
    /// The options are inconsistent with the manifest.
    Options(&'static str),
}

/// Kernel rate a UR controller can run: up to the controller rate (dense
/// mode) or below it (waypoint mode, D1).
pub(crate) fn check_kernel_rate(kernel_hz: u32, controller_hz: u32) -> Result<(), InitError> {
    if kernel_hz == 0 || kernel_hz > controller_hz {
        return Err(InitError::Options(
            "control_freq_hz must be in 1..=ur.controller_freq_hz",
        ));
    }
    Ok(())
}

/// Parse a variant's manifest: the dexhal part and the `ur:` section.
pub fn parse_variant_manifest<V: UrVariant<MAX>, const MAX: usize>(
) -> Result<(ArmManifest, vendor::UrConfig), InitError> {
    let (head, body, line) = vendor::split_manifest(V::MANIFEST);
    let manifest = ArmManifest::from_text::<V::Arm, DOF, MAX>(head).map_err(InitError::Manifest)?;
    let config = vendor::parse(body, line).map_err(InitError::Vendor)?;
    check_kernel_rate(manifest.control_freq_hz, config.controller_freq_hz)?;
    Ok((manifest, config))
}

/// First socket address of `host:port`.
#[cfg(feature = "std")]
pub(crate) fn resolve(host: &str, port: u16) -> std::io::Result<std::net::SocketAddr> {
    use std::net::ToSocketAddrs;
    (host, port).to_socket_addrs()?.next().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "host resolves to no address")
    })
}
