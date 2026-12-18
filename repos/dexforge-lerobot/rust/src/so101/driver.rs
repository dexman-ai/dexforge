//! `ArmDriver` (hardware I/O) of the five-joint SO-ARM101.
//!
//! The model, manifest and buffer contract are complete; **hardware I/O is not implemented**.
//! The real arm is a chain of Feetech STS3215 servos on a serial bus, normally driven from
//! Python by LeRobot (`lerobot`'s `SO101Follower`). A Rust serial driver would be built from the
//! Feetech protocol documentation, which was not provided; until then `connect`, `disconnect`,
//! `read_states` and `write_command` return [`ArmError::NotSupported`].
//!
//! The jaw (motor 6) follows the UR driver's gripper format: the manifest declares it
//! (`sensing.gripper`, `gripper.max_width` / `max_force`, and the `so101:` section of
//! [`super::vendor`]), and [`So101Driver::gripper_scale`] turns that into the [`GripperScale`] that
//! converts `gripper_target_width` / `gripper_width` to servo counts. The transport that will move
//! the jaw is the part that does not exist yet; closing on an object (stall detection, squeeze)
//! stays with the hardware scripts, not here.

use dexhal::math::{Arm, ArmDriver, ArmError, ArmManifest, ArmMath, ManifestError};

use super::arm::{So101, DOF, MAX_SOLUTIONS};
use super::convert::GripperScale;
use super::vendor::{self, GripperModel, So101Config};

/// Driver manifest: the dexhal keys followed by the `so101:` section.
pub const MANIFEST: &str = include_str!("../../manifest.yaml");

/// Why the manifest did not parse, or does not describe a consistent jaw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InitError {
    Manifest(ManifestError),
    Vendor(vendor::VendorError),
    /// The dexhal part and the `so101:` section disagree about the jaw.
    Options(&'static str),
}

/// Parse a manifest text: the dexhal part and the `so101:` section, and check that they agree.
fn parse_text(text: &'static str) -> Result<(ArmManifest, So101Config), InitError> {
    let (head, body, line) = vendor::split_manifest(text);
    let manifest =
        ArmManifest::from_text::<So101, DOF, MAX_SOLUTIONS>(head).map_err(InitError::Manifest)?;
    let config = vendor::parse(body, line).map_err(InitError::Vendor)?;
    let declared = config.gripper != GripperModel::None;
    if declared != manifest.has_integrated_gripper {
        return Err(InitError::Options(
            "so101.gripper and sensing.gripper must agree",
        ));
    }
    if declared && !(manifest.gripper_max_width.is_finite() && manifest.gripper_max_width > 0.0) {
        return Err(InitError::Options(
            "a declared jaw needs gripper.max_width in the dexhal part",
        ));
    }
    Ok((manifest, config))
}

/// SO-ARM101 hardware driver (I/O not implemented, see the module docs).
pub struct So101Driver {
    manifest: ArmManifest,
    vendor: So101Config,
    arm: Arm<So101, DOF, MAX_SOLUTIONS>,
}

impl So101Driver {
    /// Parse [`MANIFEST`] (the dexhal part and the `so101:` section).
    pub fn parse_manifest() -> Result<(ArmManifest, So101Config), InitError> {
        parse_text(MANIFEST)
    }

    /// Build the driver from [`MANIFEST`].
    pub fn new() -> Result<Self, InitError> {
        let (manifest, vendor) = Self::parse_manifest()?;
        Ok(Self {
            manifest,
            vendor,
            arm: Arm::new(),
        })
    }

    /// The parsed `so101:` section.
    pub fn vendor(&self) -> &So101Config {
        &self.vendor
    }

    /// Whether the manifest declares the jaw.
    pub fn has_gripper(&self) -> bool {
        self.vendor.gripper != GripperModel::None
    }

    /// The conversion of the jaw's width, speed and force to servo counts, for the given endpoints
    /// (the manifest's, or measured ones). `None` without a jaw or with equal endpoints.
    pub fn gripper_scale(&self, open: i32, closed: i32) -> Option<GripperScale> {
        let scale = GripperScale {
            open,
            closed,
            max_width: self.manifest.gripper_max_width,
            speed_range: self.vendor.gripper_speed_range,
            force_range: self.vendor.gripper_force_range,
        };
        (self.has_gripper() && scale.calibrated()).then_some(scale)
    }

    /// [`Self::gripper_scale`] at the manifest's calibrated endpoints.
    pub fn default_gripper_scale(&self) -> Option<GripperScale> {
        self.gripper_scale(
            self.vendor.gripper_open_counts,
            self.vendor.gripper_closed_counts,
        )
    }
}

impl ArmDriver for So101Driver {
    fn manifest(&self) -> &ArmManifest {
        &self.manifest
    }

    fn connect(&mut self) -> Result<(), ArmError> {
        Err(ArmError::NotSupported)
    }

    fn disconnect(&mut self) -> Result<(), ArmError> {
        Err(ArmError::NotSupported)
    }

    fn read_states(&mut self, buffer: &mut [f64], _deadline: f64) -> Result<usize, ArmError> {
        if buffer.len() < self.manifest.state_len() {
            return Err(ArmError::BufferTooSmall);
        }
        Err(ArmError::NotSupported)
    }

    fn write_command(&mut self, cmd_buffer: &[f64]) -> Result<(), ArmError> {
        if cmd_buffer.len() < self.manifest.command_len() {
            return Err(ArmError::BufferTooSmall);
        }
        Err(ArmError::NotSupported)
    }

    fn arm(&self) -> &dyn ArmMath {
        &self.arm
    }

    fn arm_mut(&mut self) -> &mut dyn ArmMath {
        &mut self.arm
    }
}

/// Run-time loading: `plugins/so101` exports this driver from a `cdylib`
/// (`dexhal_plugin::export_plugin!`). The jaw's settings come from the manifest, so the config
/// blob is ignored.
#[cfg(feature = "plugin")]
impl dexhal_plugin::PluginDriver for So101Driver {
    fn create(_config: &[u8], _clock: dexhal::math::HostClock) -> Result<Self, ArmError> {
        Self::new().map_err(|_| ArmError::Fault("so101 manifest is invalid"))
    }

    fn create_math(_config: &[u8]) -> Result<std::boxed::Box<dyn ArmMath>, ArmError> {
        Ok(std::boxed::Box::new(Arm::<So101, DOF, MAX_SOLUTIONS>::new()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dexhal::math::ArmModel;

    #[test]
    fn manifest_is_valid_for_the_model() {
        let driver = So101Driver::new().expect("manifest.yaml parses");
        assert_eq!(
            driver.manifest().name,
            <So101 as ArmModel<DOF, MAX_SOLUTIONS>>::NAME
        );
        assert_eq!(driver.arm().dof(), DOF);
    }

    #[test]
    fn the_manifest_declares_the_jaw_and_its_scale() {
        let driver = So101Driver::new().unwrap();
        assert!(driver.has_gripper());
        assert!(driver.manifest().has_integrated_gripper);
        assert_eq!(driver.vendor().gripper, GripperModel::Jaw);
        let scale = driver.default_gripper_scale().expect("calibrated jaw");
        // The scale carries the manifest's width and the section's endpoints, closing down the scale.
        assert_eq!(scale.max_width, driver.manifest().gripper_max_width);
        assert!(scale.closed < scale.open);
        assert_eq!(scale.width_to_counts(scale.max_width), scale.open);
        assert_eq!(scale.width_to_counts(0.0), scale.closed);
        assert!((scale.counts_to_width(scale.open) - scale.max_width).abs() < 1e-12);
        // The jaw's position, speed and force live in the contract's own gripper fields.
        assert!(driver.manifest().gripper_max_force > 0.0);
    }

    #[test]
    fn the_scale_takes_measured_endpoints_and_refuses_equal_ones() {
        let driver = So101Driver::new().unwrap();
        let s = driver.gripper_scale(3000, 2000).unwrap();
        assert_eq!((s.open, s.closed), (3000, 2000));
        assert_eq!(s.max_width, driver.manifest().gripper_max_width);
        assert!(driver.gripper_scale(2500, 2500).is_none());
    }

    #[test]
    fn the_jaw_does_not_change_the_arm() {
        // Five joints, one per command and state slot, jaw or not.
        let driver = So101Driver::new().unwrap();
        assert_eq!(driver.manifest().active_dof_count as usize, DOF);
        assert_eq!(driver.arm().dof(), DOF);
    }

    #[cfg(feature = "std")]
    #[test]
    fn the_two_halves_of_the_manifest_must_agree() {
        // Boxed and leaked: `from_text` wants 'static text, and a test may leak.
        let leak =
            |s: std::string::String| -> &'static str { std::boxed::Box::leak(s.into_boxed_str()) };
        // A jaw in the vendor section without `sensing.gripper`.
        let no_sensing = leak(MANIFEST.replace("  gripper: true ", "  gripper: false"));
        assert!(matches!(parse_text(no_sensing), Err(InitError::Options(_))));
        // `sensing.gripper` without a jaw in the vendor section.
        let no_jaw = leak(MANIFEST.replace("  gripper: jaw ", "  gripper: none"));
        assert!(matches!(parse_text(no_jaw), Err(InitError::Options(_))));
        // A jaw without a width.
        let no_width = leak(MANIFEST.replace("  max_width: 0.07", "  #max_width: 0.07"));
        assert!(matches!(parse_text(no_width), Err(InitError::Options(_))));
        // Equal endpoints surface the vendor error.
        let flat =
            leak(MANIFEST.replace("gripper_closed_counts: 1900", "gripper_closed_counts: 3324"));
        assert!(matches!(
            parse_text(flat),
            Err(InitError::Vendor(vendor::VendorError {
                kind: vendor::VendorErrorKind::UncalibratedGripper,
                ..
            }))
        ));
        // No `so101:` section and no sensing flag: an arm without the jaw is still a valid manifest.
        let bare = leak(
            MANIFEST
                .replace("  gripper: true ", "  gripper: false")
                .replace("  gripper: jaw ", "  gripper: none"),
        );
        let (m, v) = parse_text(bare).expect("the jaw is optional");
        assert!(!m.has_integrated_gripper);
        assert_eq!(v.gripper, GripperModel::None);
    }
}
