//! IK and dynamics timing for the doosan arms. Shared harness: `dexhal/perf/arm_timing.rs`.
//!
//! Run: `cargo test --release --manifest-path repos/dexforge-doosan/Cargo.toml --test perf -- --ignored --nocapture`

#[path = "../../../../dexhal/perf/arm_timing.rs"]
mod arm_timing;

#[test]
#[ignore = "perf: run with --release --ignored --nocapture"]
fn a0509_arm_timing() {
    use dexforge_doosan_core::A0509;
    arm_timing::measure::<A0509, 6, 16>("a0509");
}
