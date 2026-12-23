//! Five-joint SO-ARM101 (the physical arm), a standalone five-joint model. The gripper jaw is not one of
//! the five joints: the model excludes it, and the driver carries it the way the UR driver carries its
//! gripper (`vendor.rs`: the manifest's `so101:` section, `convert.rs`: width and counts).
//!
//! `generated_dynamics.rs` is generated from `so101.urdf` by
//! `codegen/generate_dynamics.py` (the chain comes from `codegen/make_chain.py`); `model.rs`
//! (numeric IK on top of them), `arm.rs` and `driver.rs` are hand-written. The test data is
//! generated too and is independent of the code under test: `dynamics_test_data.*` is Pinocchio on
//! `so101.urdf` (`codegen/generate_dynamics_test_data.py`), and `reference_data.*` is Pinocchio on
//! the *unmodified* upstream URDF (`codegen/generate_reference_data.py`).

pub mod arm;
#[cfg(feature = "std")]
pub mod bus;
pub mod convert;
pub mod driver;
pub mod feetech;
pub mod generated_dynamics;
pub mod model;
#[cfg(feature = "std")]
pub mod options;
pub mod vendor;

/// The entry points every arm module exposes (`fk`, `solve`, `TolerancePolicy`), so generic
/// consumers such as the plugin bindings treat this arm like the scaffolded ones. `solve`
/// ignores `allow_refinement`: the five real joints are always polished.
pub mod ik_solver {
    use dexhal::math::Pose;
    pub use dexhal::math::TolerancePolicy;

    pub use super::model::{fk, DOF, MAX_SOLUTIONS};

    /// See [`super::model::solve`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        target: &Pose,
        max_solutions: Option<usize>,
        q_seed: Option<&[f64; DOF]>,
        respect_limits: bool,
        _allow_refinement: bool,
        policy: TolerancePolicy,
        refinement_max_iters: usize,
    ) -> [Option<[f64; DOF]>; MAX_SOLUTIONS] {
        super::model::solve(
            target,
            max_solutions,
            q_seed,
            respect_limits,
            policy,
            refinement_max_iters,
        )
    }
}

pub use arm::{So101, DOF, MAX_SOLUTIONS};
pub use convert::{GripperCounts, GripperScale, GRIPPER_HOLD};
pub use driver::{InitError, So101Driver, MANIFEST};
#[cfg(feature = "std")]
pub use options::So101Options;
pub use vendor::{GripperModel, So101Config};

#[cfg(test)]
mod dynamics_parity {
    #[test]
    fn matches_pinocchio_gravity_mass_coriolis_and_inverse_dynamics() {
        crate::datasets::check_dynamics::<super::So101, { super::DOF }, { super::MAX_SOLUTIONS }>(
            include_bytes!("dynamics_test_data.bin"),
            &crate::datasets::DEFAULT_GRAVITY,
        );
    }
}
