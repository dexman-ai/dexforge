//! dexhal plugin for the Franka Franka Panda ([`dexforge_franka_core::FrankaPandaDriver`]).
//!
//! Scaffolded by `codegen/scaffold.py`. Hosts load the `cdylib` at run time
//! (`dexhal_plugin::Plugin::load`, or a dexzero arm config's `plugin:`) and
//! reach the driver's manifest, model and I/O through the C ABI. The
//! `PluginDriver` impl lives next to the driver in `driver.rs`.

pub type Driver = dexforge_franka_core::FrankaPandaDriver;

dexhal_plugin::export_plugin!(Driver);
