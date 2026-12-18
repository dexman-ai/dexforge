//! `ArmDriver` (hardware I/O) of the Franka Panda.
//!
//! Scaffolded by `codegen/scaffold.py`; the coding agent replaces every
//! `TODO(agent)` with the OEM hardware API / protocol implementation (see
//! `dexhal/mock/rust` for a complete reference driver). Gate any OS or
//! vendor-SDK I/O behind the crate's `std` feature.

use dexhal::math::{Arm, ArmDriver, ArmError, ArmManifest, ArmMath, ManifestError};

use super::arm::{FrankaPanda, DOF, MAX_SOLUTIONS};

/// Driver manifest, validated by [`ArmManifest::from_text`].
pub const MANIFEST: &str = include_str!("../../../manifest.yaml");

/// Franka Panda hardware driver.
pub struct FrankaPandaDriver {
    manifest: ArmManifest,
    arm: Arm<FrankaPanda, DOF, MAX_SOLUTIONS>,
}

impl FrankaPandaDriver {
    /// Build the driver from [`MANIFEST`].
    pub fn new() -> Result<Self, ManifestError> {
        Ok(Self {
            manifest: ArmManifest::from_text::<FrankaPanda, DOF, MAX_SOLUTIONS>(MANIFEST)?,
            arm: Arm::new(),
        })
    }
}

impl ArmDriver for FrankaPandaDriver {
    fn manifest(&self) -> &ArmManifest {
        &self.manifest
    }

    fn connect(&mut self) -> Result<(), ArmError> {
        // TODO(agent): open the OEM connection / session.
        Err(ArmError::NotSupported)
    }

    fn disconnect(&mut self) -> Result<(), ArmError> {
        // TODO(agent): close the OEM connection / session.
        Err(ArmError::NotSupported)
    }

    fn read_states(&mut self, buffer: &mut [f64], _deadline: f64) -> Result<usize, ArmError> {
        if buffer.len() < self.manifest.state_len() {
            return Err(ArmError::BufferTooSmall);
        }
        // TODO(agent): drain every sample pending in the transport, oldest first,
        // into consecutive `state_len` records (fill a `CoreState` and `write_to`
        // each); return the count. Block only until `deadline` (host clock; 0 is
        // non-blocking) when nothing is pending, then `ArmError::Timeout`. No
        // threads or timers in the driver.
        Err(ArmError::NotSupported)
    }

    fn write_command(&mut self, cmd_buffer: &[f64]) -> Result<(), ArmError> {
        if cmd_buffer.len() < self.manifest.command_len() {
            return Err(ArmError::BufferTooSmall);
        }
        // TODO(agent): decode with `CoreCommand::read_from` and send to the OEM controller.
        Err(ArmError::NotSupported)
    }

    fn arm(&self) -> &dyn ArmMath {
        &self.arm
    }

    fn arm_mut(&mut self) -> &mut dyn ArmMath {
        &mut self.arm
    }
}

/// Run-time loading: `plugins/franka_panda` exports this driver from a `cdylib`
/// (`dexhal_plugin::export_plugin!`). The driver takes no configuration yet,
/// so the config blob is ignored.
#[cfg(feature = "plugin")]
impl dexhal_plugin::PluginDriver for FrankaPandaDriver {
    fn create(_config: &[u8], _clock: dexhal::math::HostClock) -> Result<Self, ArmError> {
        Self::new().map_err(|_| ArmError::Fault("franka_panda manifest is invalid"))
    }

    fn create_math(_config: &[u8]) -> Result<std::boxed::Box<dyn ArmMath>, ArmError> {
        Ok(std::boxed::Box::new(Arm::<FrankaPanda, DOF, MAX_SOLUTIONS>::new()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dexhal::math::ArmModel;

    #[test]
    fn manifest_is_valid_for_the_model() {
        let driver = FrankaPandaDriver::new().expect("manifest.yaml parses");
        assert_eq!(driver.manifest().name, <FrankaPanda as ArmModel<DOF, MAX_SOLUTIONS>>::NAME);
        assert_eq!(driver.arm().dof(), DOF);
    }
}
