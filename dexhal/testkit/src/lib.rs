//! Test harnesses shared by the vendor crates, for vendors that live in their own repository.
//!
//! The sources stay in `dexhal/conformance` and `dexhal/perf`, so crates inside this repository can
//! keep including them with `#[path]`.

#[path = "../../conformance/ik_path.rs"]
pub mod ik_path;

#[path = "../../perf/arm_timing.rs"]
pub mod arm_timing;
