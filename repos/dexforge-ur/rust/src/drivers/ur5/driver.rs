//! Variants of the Ur5: the shared [`crate::ur::UrDriver`] with this model's
//! kinematics and a variant manifest. There is no model-specific driver code.

use super::arm::{Ur5, MAX_SOLUTIONS};
#[cfg(feature = "std")]
use crate::ur::UrDriver;
use crate::ur::UrVariant;

/// UR5e without a gripper.
pub struct Ur5Variant;

impl UrVariant<MAX_SOLUTIONS> for Ur5Variant {
    type Arm = Ur5;
    const MANIFEST: &'static str = include_str!("../../../manifest.yaml");
    const ROBOT_TYPE: (i32, i32) = (1, 3);
}

/// UR5e with a Robotiq 2F-85 gripper.
pub struct Ur5RobotiqVariant;

impl UrVariant<MAX_SOLUTIONS> for Ur5RobotiqVariant {
    type Arm = Ur5;
    const MANIFEST: &'static str = include_str!("../../../manifest_ur5_robotiq.yaml");
    const ROBOT_TYPE: (i32, i32) = (1, 3);
}

/// Manifest of the default variant.
pub const MANIFEST: &str = <Ur5Variant as UrVariant<MAX_SOLUTIONS>>::MANIFEST;

/// UR5e without a gripper.
#[cfg(feature = "std")]
pub type Ur5Driver = UrDriver<Ur5Variant, MAX_SOLUTIONS>;

/// UR5e with a Robotiq 2F-85 gripper.
#[cfg(feature = "std")]
pub type Ur5RobotiqDriver = UrDriver<Ur5RobotiqVariant, MAX_SOLUTIONS>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ur::parse_variant_manifest;
    use dexhal::math::ArmModel;

    #[test]
    fn ur5variant_manifest_is_valid_for_the_model() {
        let (m, _) =
            parse_variant_manifest::<Ur5Variant, MAX_SOLUTIONS>().expect("manifest parses");
        assert_eq!(m.name, <Ur5 as ArmModel<6, MAX_SOLUTIONS>>::NAME);
    }

    #[test]
    fn ur5robotiqvariant_manifest_is_valid_for_the_model() {
        let (m, _) =
            parse_variant_manifest::<Ur5RobotiqVariant, MAX_SOLUTIONS>().expect("manifest parses");
        assert_eq!(m.name, <Ur5 as ArmModel<6, MAX_SOLUTIONS>>::NAME);
    }

    #[cfg(feature = "std")]
    #[test]
    fn kernel_rate_selects_waypoint_mode() {
        use crate::ur::{InitError, UrOptions};
        use dexhal::math::{ActiveMode, ArmDriver};

        let dense = Ur5Driver::new(UrOptions::default(), dexhal_plugin::perf_counter).unwrap();
        assert!(!dense.waypoint_mode());
        assert_eq!(dense.manifest().control_freq_hz, 500);
        assert!(dense
            .manifest()
            .supports_mode(ActiveMode::CartesianAdmittance));

        let o = UrOptions::parse(b"control_freq_hz=100").unwrap();
        let sparse = Ur5Driver::new(o, dexhal_plugin::perf_counter).unwrap();
        assert!(sparse.waypoint_mode());
        assert_eq!(sparse.manifest().control_freq_hz, 100);

        for hz in [0, 501] {
            let o = UrOptions {
                control_freq_hz: Some(hz),
                ..UrOptions::default()
            };
            assert!(
                matches!(
                    Ur5Driver::new(o, dexhal_plugin::perf_counter),
                    Err(InitError::Options(_))
                ),
                "{hz} Hz"
            );
        }
    }
}
