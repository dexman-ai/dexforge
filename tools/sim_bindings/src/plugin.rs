//! `PluginMath`: the host-side model of a dexhal driver plugin (`.dll` / `.so` /
//! `.dylib`), loaded through `dexhal_plugin` exactly as the dexzero kernel loads
//! its planner model (`Plugin::load` → `create_math(config)`), so FK and IK here
//! run the same code, TCP offset and calibration as the kernel's queries.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use dexhal::math::{ArmMath, IkKind, MAX_DOF};
use dexhal_plugin::{LoadedMath, Plugin};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// Upper bound on the solutions of any arm (`ik_all` buffer).
const MAX_IK_SOLUTIONS: usize = 64;

/// Callable from any thread (viser runs callbacks on a worker pool): the model is
/// `Send` but not `Sync`, so it sits behind a lock.
#[pyclass]
pub struct PluginMath {
	math: Mutex<LoadedMath>,
	dof: usize,
}

impl PluginMath {
	fn math(&self) -> MutexGuard<'_, LoadedMath> {
		self.math.lock().unwrap_or_else(|e| e.into_inner())
	}

	fn padded(&self, name: &str, q: Vec<f64>) -> PyResult<[f64; MAX_DOF]> {
		if q.len() != self.dof {
			return Err(PyValueError::new_err(format!(
				"{name} must have {} elements, got {}",
				self.dof,
				q.len()
			)));
		}
		let mut out = [0.0; MAX_DOF];
		out[..self.dof].copy_from_slice(&q);
		Ok(out)
	}
}

fn pose7(pose: Vec<f64>) -> PyResult<[f64; 7]> {
	pose.try_into()
		.map_err(|_| PyValueError::new_err("pose must have 7 elements [x, y, z, qx, qy, qz, qw]"))
}

#[pymethods]
impl PluginMath {
	/// Load the plugin library at `path` (trusted code: loading runs it) and build its
	/// host-side model from `config`, the same blob as the kernel's `[arm] params`.
	#[new]
	#[pyo3(signature = (path, config = ""))]
	fn new(path: PathBuf, config: &str) -> PyResult<Self> {
		// SAFETY: the caller names a dexhal driver plugin; it stays loaded for the process.
		let plugin = unsafe { Plugin::load(&path) }
			.map_err(|e| PyRuntimeError::new_err(format!("{}: {e}", path.display())))?;
		let math = plugin
			.create_math(config.as_bytes())
			.map_err(|e| PyRuntimeError::new_err(format!("{}: create_math: {e:?}", path.display())))?;
		let dof = math.dof();
		Ok(PluginMath { math: Mutex::new(math), dof })
	}

	#[getter]
	fn dof(&self) -> usize {
		self.dof
	}

	#[getter]
	fn is_calibrated(&self) -> bool {
		self.math().is_calibrated()
	}

	/// TCP pose `[x, y, z, qx, qy, qz, qw]` (base frame) at `q`.
	fn fk_pose(&self, q: Vec<f64>) -> PyResult<Vec<f64>> {
		let q = self.padded("q", q)?;
		self.math()
			.forward_kinematics(&q)
			.map(|p| p.to_vec())
			.ok_or_else(|| PyValueError::new_err("q must be finite"))
	}

	/// One solution for `pose`, or `None` (see dexhal `Arm::ik_one`); `kind` is
	/// `"near"` (default) or `"fast"`.
	#[pyo3(signature = (pose, q_seed, kind = "near"))]
	fn ik_one(&self, pose: Vec<f64>, q_seed: Vec<f64>, kind: &str) -> PyResult<Option<Vec<f64>>> {
		let kind = match kind {
			"near" => IkKind::Near,
			"fast" => IkKind::Fast,
			other => {
				return Err(PyValueError::new_err(format!(
					"kind must be \"near\" or \"fast\", got {other:?}"
				)))
			}
		};
		let seed = self.padded("q_seed", q_seed)?;
		Ok(self
			.math()
			.ik_one(&pose7(pose)?, &seed, kind)
			.map(|q| q[..self.dof].to_vec()))
	}

	/// Every solution for `pose` within the joint limits (see dexhal `Arm::ik_all`), the
	/// kernel's IK query: with `q_seed`, least joint travel from the seed first, each
	/// joint on the seed's 2π turn when the limits allow.
	#[pyo3(signature = (pose, q_seed = None))]
	fn ik_all(&self, pose: Vec<f64>, q_seed: Option<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
		let seed = q_seed.map(|s| self.padded("q_seed", s)).transpose()?;
		let mut out = [[0.0; MAX_DOF]; MAX_IK_SOLUTIONS];
		let n = self.math().ik_all(&pose7(pose)?, seed.as_ref(), &mut out);
		Ok(out[..n].iter().map(|q| q[..self.dof].to_vec()).collect())
	}
}
