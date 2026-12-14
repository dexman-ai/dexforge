//! dexhal plugin for the Flexiv Rizon4 ([`dexforge_flexiv_core::Rizon4Driver`]).
//!
//! Scaffolded by `codegen/scaffold.py`. Hosts load the `cdylib` at run time
//! (`dexhal_plugin::Plugin::load`, or a dexzero arm config's `plugin:`) and
//! reach the driver's manifest, model and I/O through the C ABI. The
//! `PluginDriver` impl lives next to the driver in `driver.rs`.

pub type Driver = dexforge_flexiv_core::Rizon4Driver;

dexhal_plugin::export_plugin!(Driver);
