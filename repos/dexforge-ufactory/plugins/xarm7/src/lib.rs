//! dexhal plugin for the Ufactory Xarm7 ([`dexforge_ufactory_core::Xarm7Driver`]).
//!
//! Scaffolded by `codegen/scaffold.py`. Hosts load the `cdylib` at run time
//! (`dexhal_plugin::Plugin::load`, or a dexzero arm config's `plugin:`) and
//! reach the driver's manifest, model and I/O through the C ABI. The
//! `PluginDriver` impl lives next to the driver in `driver.rs`.

pub type Driver = dexforge_ufactory_core::Xarm7Driver;

dexhal_plugin::export_plugin!(Driver);
