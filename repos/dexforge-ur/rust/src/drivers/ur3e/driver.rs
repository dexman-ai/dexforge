//! Variants of the Ur3e: the shared [`crate::ur::UrDriver`] with this model's
//! kinematics and a variant manifest. There is no model-specific driver code.

use super::arm::{Ur3e, MAX_SOLUTIONS};
#[cfg(feature = "std")]
use crate::ur::UrDriver;
use crate::ur::UrVariant;

/// UR3e without a gripper.
pub struct Ur3eVariant;

impl UrVariant<MAX_SOLUTIONS> for Ur3eVariant {
    type Arm = Ur3e;
    const MANIFEST: &'static str = include_str!("../../../manifest_ur3e.yaml");
    const ROBOT_TYPE: (i32, i32) = (3, 3);
}

/// Manifest of the default variant.
pub const MANIFEST: &str = <Ur3eVariant as UrVariant<MAX_SOLUTIONS>>::MANIFEST;

/// UR3e without a gripper.
#[cfg(feature = "std")]
pub type Ur3eDriver = UrDriver<Ur3eVariant, MAX_SOLUTIONS>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ur::parse_variant_manifest;
    use dexhal::math::ArmModel;

    #[test]
    fn ur3evariant_manifest_is_valid_for_the_model() {
        let (m, _) =
            parse_variant_manifest::<Ur3eVariant, MAX_SOLUTIONS>().expect("manifest parses");
        assert_eq!(m.name, <Ur3e as ArmModel<6, MAX_SOLUTIONS>>::NAME);
    }
}
