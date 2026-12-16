//! `dexhal-plugin` support: every [`UrDriver`] can be exported from a
//! `cdylib` with `dexhal_plugin::export_plugin!(UrDriver<Variant, MAX>)`
//! (see `plugins/`). The config blob is parsed by [`UrOptions::parse`].

use std::boxed::Box;

use dexhal::math::{ArmError, ArmMath, HostClock};
use dexhal_plugin::PluginDriver;

use super::{driver::model_math, InitError, UrDriver, UrOptions, UrVariant};

fn init_error(e: InitError) -> ArmError {
    match e {
        InitError::Manifest(_) => ArmError::Fault("UR manifest is invalid"),
        InitError::Vendor(_) => ArmError::Fault("UR manifest `ur:` section is invalid"),
        InitError::Options(why) => ArmError::Fault(why),
    }
}

impl<V: UrVariant<MAX>, const MAX: usize> PluginDriver for UrDriver<V, MAX> {
    fn create(config: &[u8], clock: HostClock) -> Result<Self, ArmError> {
        UrDriver::new(UrOptions::parse(config)?, clock).map_err(init_error)
    }

    /// The same arm as the driver's model, including the `model=` file.
    fn create_math(config: &[u8]) -> Result<Box<dyn ArmMath>, ArmError> {
        let arm = model_math::<V, MAX>(&UrOptions::parse(config)?).map_err(init_error)?;
        Ok(Box::new(arm))
    }
}
