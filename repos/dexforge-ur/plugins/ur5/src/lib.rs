//! dexhal plugin for the UR5e: the shared
//! [`dexforge_ur_core::ur::UrDriver`] with the `Ur5Variant` manifest.
//!
//! Config blob: see [`dexforge_ur_core::ur::UrOptions::parse`]
//! (`host=192.168.1.10;power_on=true;timeout_ms=2000`).

pub type Driver = dexforge_ur_core::ur::UrDriver<
    dexforge_ur_core::Ur5Variant,
    { dexforge_ur_core::drivers::ur5::MAX_SOLUTIONS },
>;

dexhal_plugin::export_plugin!(Driver);
