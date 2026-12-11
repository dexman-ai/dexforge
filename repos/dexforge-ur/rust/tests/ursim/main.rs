//! Tests against URSim, never a real arm. Built only with the `ursim`
//! feature:
//!
//! ```text
//! cargo ursim                     # alias in .cargo/config.toml
//! cargo test -p dexforge-ur-core --features ursim --test ursim [-- --nocapture]
//! ```
//!
//! `UR_SIM` selects the simulator (default 127.0.0.1: URSim in local
//! Docker / WSL); an address equal to `UR_REAL` (the hardware suite's arm) is
//! refused. Tests run one at a time ([`serial`]).
//!
//! - [`script`]: every program compiles on the controller (nothing runs);
//!   errors are reported with module and line.
//! - [`lifecycle`]: `connect` powers on and releases the brakes.
//! - [`driver`]: modes, reflexes, config plane, waypoints, admittance. The
//!   arm moves a few centimetres / tenths of a radian around its current
//!   pose; wrench injection (`test_injection=true`) stands in for contact.

#[path = "../common/mod.rs"]
mod common;
mod driver;
mod lifecycle;
mod script;

use std::time::{Duration, Instant};

use dexforge_ur_core::ur::registers::{cmd_type, CONTRACT_VERSION};
use dexforge_ur_core::ur::UrOptions;
use dexforge_ur_core::{Ur3eDriver, Ur5Driver};
use common::*;
use dexhal::math::{ActiveMode, ArmDriver, CoreCommand, Payload};

/// `UR_SIM`, or URSim in local Docker / WSL (ports forwarded to localhost).
/// These tests move the arm without a workspace check, so they refuse the
/// real arm's address (`UR_REAL`).
fn host() -> String {
    let var = |name| {
        std::env::var(name)
            .ok()
            .map(|h: String| h.trim().to_owned())
    };
    let sim = var("UR_SIM")
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "127.0.0.1".into());
    if var("UR_REAL").is_some_and(|real| real.eq_ignore_ascii_case(&sim)) {
        panic!("UR_SIM ({sim}) is the real arm (UR_REAL): the URSim tests run only on URSim");
    }
    sim
}

/// There is one controller: the tests take turns.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static URSIM: std::sync::Mutex<()> = std::sync::Mutex::new(());
    URSIM.lock().unwrap_or_else(|e| e.into_inner())
}

fn connect<D: ArmDriver>(d: D) -> Rig<D> {
    let mut rig = Rig::new(d);
    rig.d.connect().expect("connect");
    let s = rig.idle(0.3);
    assert_eq!(s.fault_code, 0.0, "fault after connect");
    rig
}

fn options(host: &str) -> UrOptions {
    let mut o = UrOptions::new(host);
    o.test_injection = true;
    o
}
