//! `ArmDriver` (hardware I/O) of the five-joint SO-ARM101.
//!
//! The model, manifest and buffer contract are complete; **hardware I/O is not implemented**.
//! The real arm is a chain of Feetech STS3215 servos on a serial bus, normally driven from
//! Python by LeRobot (`lerobot`'s `SO101Follower`). A Rust serial driver would be built from the
//! Feetech protocol documentation, which was not provided; until then `connect`, `disconnect`,
//! `read_states` and `write_command` return [`ArmError::NotSupported`]. The MuJoCo simulator
//! (`tools/sim_driver.py`) implements this same contract against a physics model instead.

use dexhal::math::{Arm, ArmDriver, ArmError, ArmManifest, ArmMath, ManifestError};

use super::arm::{So101, DOF, MAX_SOLUTIONS};

/// Driver manifest, validated by [`ArmManifest::from_text`].
pub const MANIFEST: &str = include_str!("../../manifest.yaml");

/// SO-ARM101 hardware driver (I/O not implemented, see the module docs).
pub struct So101Driver {
    manifest: ArmManifest,
    arm: Arm<So101, DOF, MAX_SOLUTIONS>,
}

impl So101Driver {
    /// Build the driver from [`MANIFEST`].
    pub fn new() -> Result<Self, ManifestError> {
        Ok(Self {
            manifest: ArmManifest::from_text::<So101, DOF, MAX_SOLUTIONS>(MANIFEST)?,
            arm: Arm::new(),
        })
    }

    /// Parse and validate [`MANIFEST`] without building a driver. The `()` stands in for the
    /// vendor config other drivers return, so the bindings can call every driver the same way.
    pub fn parse_manifest() -> Result<(ArmManifest, ()), ManifestError> {
        Ok((ArmManifest::from_text::<So101, DOF, MAX_SOLUTIONS>(MANIFEST)?, ()))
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
/// (`dexhal_plugin::export_plugin!`). The driver takes no configuration yet,
/// so the config blob is ignored.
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
}
