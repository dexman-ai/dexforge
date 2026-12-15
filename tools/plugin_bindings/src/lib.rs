//! Python access to dexhal driver plugins for the DexForge tools.
//!
//! One class, [`plugin::PluginMath`]: the model of any arm, loaded from its
//! driver plugin at run time. Nothing here is compiled against an OEM crate.

mod plugin;

use pyo3::prelude::*;

#[pymodule]
fn dexforge_plugin(m: &Bound<'_, PyModule>) -> PyResult<()> {
	m.add_class::<plugin::PluginMath>()?;
	Ok(())
}
