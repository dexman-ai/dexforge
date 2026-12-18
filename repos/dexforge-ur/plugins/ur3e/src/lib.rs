//! dexhal plugin for the UR3e: the shared
//! [`dexforge_ur_core::ur::UrDriver`] with the `Ur3eVariant` manifest.
//!
//! Config blob: see [`dexforge_ur_core::ur::UrOptions::parse`]
//! (`host=192.168.1.10;power_on=true;timeout_ms=2000`).

pub type Driver = dexforge_ur_core::ur::UrDriver<
    dexforge_ur_core::Ur3eVariant,
    { dexforge_ur_core::drivers::ur3e::MAX_SOLUTIONS },
>;

dexhal_plugin::export_plugin!(Driver);
