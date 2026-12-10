//! `dexhal-plugin` support: every [`UrDriver`] can be exported from a
//! `cdylib` with `dexhal_plugin::export_plugin!(UrDriver<Variant, MAX>)`
//! (see `plugins/`). The config blob is parsed by [`UrOptions::parse`].

use std::boxed::Box;

use dexhal::math::{Arm, ArmError, ArmMath, HostClock};
use dexhal_plugin::PluginDriver;

use super::{InitError, UrDriver, UrOptions, UrVariant, DOF};

impl<V: UrVariant<MAX>, const MAX: usize> PluginDriver for UrDriver<V, MAX> {
    fn create(config: &[u8], clock: HostClock) -> Result<Self, ArmError> {
        UrDriver::new(UrOptions::parse(config)?, clock).map_err(|e| match e {
            InitError::Manifest(_) => ArmError::Fault("UR manifest is invalid"),
            InitError::Vendor(_) => ArmError::Fault("UR manifest `ur:` section is invalid"),
            InitError::Options(why) => ArmError::Fault(why),
        })
    }

    fn create_math() -> Box<dyn ArmMath> {
        Box::new(Arm::<V::Arm, DOF, MAX>::new())
    }
}
