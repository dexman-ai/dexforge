//! Register contract v2 (spec.md B3, D8): the single source of the RTDE
//! register layout shared by the driver and the URScript programs.
//!
//! Only the upper register range (24–47) is used, so fieldbus / PLC users of
//! the lower range keep working. The script receives every number below as a
//! load-time constant generated from [`SCRIPT_CONSTANTS`], so the two sides
//! cannot disagree.

/// Version echoed by the script in [`output_int::CONTRACT_VERSION`].
pub const CONTRACT_VERSION: i32 = 3;

/// First register of the range used by the contract.
pub const FIRST: usize = 24;
/// One past the last usable register (RTDE exposes 0–47).
pub const END: usize = 48;

/// Input integer registers.
pub mod input_int {
    /// Fixed: `cmd_timestamp`, µs mod 2³¹ (C1).
    pub const CMD_TIMESTAMP: usize = 24;
    /// Fixed: [`super::cmd_type`].
    pub const CMD_TYPE: usize = 25;
    /// Fixed: reflex action (−1 disabled, else the dexhal action code).
    pub const REFLEX_ACTION: usize = 26;
    /// Fixed: watchdog limit in cycles (≤ 0: the script default).
    pub const WATCHDOG_CYCLES: usize = 27;
    /// Fixed: gripper target position (counts; −1 with speed 0 holds).
    pub const GRIPPER_POSITION: usize = 28;
    /// Fixed: gripper speed (counts).
    pub const GRIPPER_SPEED: usize = 29;
    /// Fixed: gripper force (counts).
    pub const GRIPPER_FORCE: usize = 30;
    /// Fixed: [`super::flags`] requests.
    pub const CMD_FLAGS: usize = 31;
    /// Config only: block id ([`super::block`]).
    pub const CONFIG_BLOCK: usize = 32;
    /// Config only: sequence number, echoed in the ack.
    pub const CONFIG_SEQ: usize = 33;
    /// Fixed: `CoreCommand::hw_timestamp`, the controller time of the state
    /// the command was computed from, in ms mod 2³¹ (WI-39). Waypoint
    /// segments are scheduled from its differences.
    pub const HW_TIMESTAMP: usize = 34;
    /// Registers sent in every packet (24..=34).
    pub const SENT: core::ops::RangeInclusive<usize> = CMD_TIMESTAMP..=HW_TIMESTAMP;
    /// Fixed registers, valid in every packet (and [`HW_TIMESTAMP`]).
    pub const FIXED: core::ops::RangeInclusive<usize> = CMD_TIMESTAMP..=CMD_FLAGS;
}

/// Input double registers.
pub mod input_double {
    /// Motion: `target_q`, rotation-vector pose or twist (6).
    pub const TARGET: usize = 24;
    /// Motion: `target_qd` or twist feedforward (6).
    pub const FEEDFORWARD: usize = 30;
    /// Motion: `target_wrench` bias (6), modes 40 and 50.
    pub const WRENCH_BIAS: usize = 36;
    /// Motion: per-axis reflex thresholds (6); ≤ 0 disables an axis.
    pub const REFLEX_THRESHOLD: usize = 42;
    /// Config: block payload (up to 24 values).
    pub const CONFIG_PAYLOAD: usize = 24;
    /// Number of payload doubles.
    pub const COUNT: usize = 24;
}

/// Output integer registers.
pub mod output_int {
    pub const CMD_TIMESTAMP_ECHO: usize = 24;
    pub const STALE_COUNT: usize = 25;
    /// `native_reflex_fired` ([`super::reflex`]).
    pub const REFLEX_FIRED: usize = 26;
    /// Applied `cmd_type` this cycle (90 on a config cycle).
    pub const APPLIED_CMD_TYPE: usize = 27;
    pub const OVERRIDE_STEPS: usize = 28;
    /// [`super::override_type`].
    pub const OVERRIDE_TYPE: usize = 29;
    /// Controller cycles the control loop missed since the script started
    /// (the motion thread held the last velocity for them); −1: not measured.
    pub const CYCLE_OVERRUNS: usize = 30;
    pub const CONTRACT_VERSION: usize = 31;
    pub const CONFIG_ACK_SEQ: usize = 32;
    /// [`super::config_result`].
    pub const CONFIG_RESULT: usize = 33;
    /// Bit 0: `tare_pending`.
    pub const FLAGS: usize = 34;
    pub const GRIPPER_CMD_TIMESTAMP_ECHO: usize = 35;
    pub const GRIPPER_ACTUAL: usize = 36;
    pub const GRIPPER_TARGET: usize = 37;
    pub const GRIPPER_OBJECT: usize = 38;
    pub const GRIPPER_IN_MOTION: usize = 39;
    /// [`super::flags`] echo.
    pub const CMD_FLAGS_ECHO: usize = 40;
    /// Gripper thread → arm loop mailbox: 1 once the requested calibration
    /// ran, 0 when the request bit is clear.
    pub const GRIPPER_CALIBRATED: usize = 41;
    /// Counts in effect on the gripper thread (manifest, or the last
    /// calibration on request).
    pub const GRIPPER_OPEN_COUNTS: usize = 42;
    pub const GRIPPER_CLOSED_COUNTS: usize = 43;
    /// Registers read by the driver (24..=43).
    pub const READ: core::ops::RangeInclusive<usize> = CMD_TIMESTAMP_ECHO..=GRIPPER_CLOSED_COUNTS;
}

/// Output double registers.
pub mod output_double {
    pub const CONTACT_DURATION: usize = 24;
    pub const REFLEX_DURATION: usize = 25;
    /// Executed command (6).
    pub const EXECUTED_CMD: usize = 26;
    /// Per-axis EMA of the TCP wrench, base frame (6).
    pub const FILTERED_WRENCH: usize = 32;
    /// Registers read by the driver (24..=37).
    pub const READ: core::ops::RangeInclusive<usize> = CONTACT_DURATION..=FILTERED_WRENCH + 5;
}

/// `cmd_type` values (input int 25).
pub mod cmd_type {
    pub const STOP: i32 = 0;
    pub const SPEEDJ: i32 = 20;
    pub const SPEEDL: i32 = 21;
    pub const SERVO_J: i32 = 30;
    pub const SERVO_L: i32 = 31;
    pub const WRENCH: i32 = 40;
    pub const ADMITTANCE: i32 = 50;
    pub const CONFIG: i32 = 90;
    /// Script-internal: the YIELD reflex (never sent).
    pub const EXEC_YIELD: i32 = 99;
}

/// Config blocks (B3) and their payload lengths.
pub mod block {
    /// mass, CoG (3), inertia (6), TCP rotation-vector pose (6), gravity (3).
    pub const PAYLOAD_TCP_GRAVITY: i32 = 1;
    /// filter tau, contact force / torque, safety force / torque, reflex
    /// frame rotation vector (3).
    pub const FORCE_DETECTION: i32 = 2;
    /// M (6), D (6), K (6), task frame pose (6).
    pub const ADMITTANCE: i32 = 3;
    /// joint speed (6), joint accel (6), linear speed / accel, rotational
    /// speed / accel.
    pub const LIMITS: i32 = 4;
    /// Wrench added to `get_tcp_force()` (6); only with `TEST_INJECTION`.
    pub const TEST_INJECTION: i32 = 5;
    /// Per-axis deadband (6, base axes) on the filtered wrench driving
    /// `CMD_WRENCH` and `CMD_ADMITTANCE`; accepted while moving.
    pub const WRENCH_DEADBAND: i32 = 6;

    /// Payload length of block `id`, or `None` for an unknown block.
    pub const fn len(id: i32) -> Option<usize> {
        match id {
            PAYLOAD_TCP_GRAVITY => Some(19),
            FORCE_DETECTION => Some(8),
            ADMITTANCE => Some(24),
            LIMITS => Some(16),
            TEST_INJECTION => Some(6),
            WRENCH_DEADBAND => Some(6),
            _ => None,
        }
    }
}

/// Config results (output int 33).
pub mod config_result {
    pub const OK: i32 = 0;
    pub const UNKNOWN: i32 = 1;
    pub const NOT_ALLOWED: i32 = 2;
    pub const INVALID: i32 = 3;
}

/// Command flag bits (input int 31) and their echo (output int 40).
pub mod flags {
    /// Tare the FT sensor (`zero_ftsensor()`), at standstill only.
    pub const TARE: i32 = 1;
    /// Rerun the gripper calibration routine.
    pub const GRIPPER_CALIBRATE: i32 = 2;
    /// Echo only: the tare request was refused (not at standstill).
    pub const TARE_REFUSED: i32 = 256;
    /// Echo only: the calibration request was refused (no gripper).
    pub const GRIPPER_CALIBRATE_REFUSED: i32 = 512;
}

/// `native_reflex_fired` codes (C3).
pub mod reflex {
    pub const ARMED: i32 = 0;
    pub const COMMANDED: i32 = 1;
    pub const SAFETY: i32 = 2;
    /// dexhal reflex action codes.
    pub const ACTION_STOP: i32 = 0;
    pub const ACTION_YIELD: i32 = 1;
    pub const ACTION_RETRACT: i32 = 2;
    /// No native reflex.
    pub const ACTION_DISABLED: i32 = -1;
}

/// Override type (output int 29).
pub mod override_type {
    pub const NONE: i32 = 0;
    /// Commanded reflex latch.
    pub const REFLEX: i32 = 1;
    /// Safety force limit latch.
    pub const SAFETY: i32 = 2;
    /// Script watchdog (stale `cmd_timestamp`).
    pub const WATCHDOG: i32 = 3;
    /// The Cartesian target of this cycle has no controller IK solution near
    /// the actual joints (workspace boundary, singularity, branch change):
    /// the arm holds. Not latched; clears when a reachable target arrives.
    pub const UNREACHABLE: i32 = 4;
}

/// Integer constants injected into the scripts, by name.
pub const SCRIPT_CONSTANTS: &[(&str, i32)] = &[
    ("CONTRACT_VERSION", CONTRACT_VERSION),
    ("IN_CMD_TIMESTAMP", input_int::CMD_TIMESTAMP as i32),
    ("IN_CMD_TYPE", input_int::CMD_TYPE as i32),
    ("IN_REFLEX_ACTION", input_int::REFLEX_ACTION as i32),
    ("IN_WATCHDOG_CYCLES", input_int::WATCHDOG_CYCLES as i32),
    ("IN_GRIPPER_POSITION", input_int::GRIPPER_POSITION as i32),
    ("IN_GRIPPER_SPEED", input_int::GRIPPER_SPEED as i32),
    ("IN_GRIPPER_FORCE", input_int::GRIPPER_FORCE as i32),
    ("IN_CMD_FLAGS", input_int::CMD_FLAGS as i32),
    ("IN_CONFIG_BLOCK", input_int::CONFIG_BLOCK as i32),
    ("IN_CONFIG_SEQ", input_int::CONFIG_SEQ as i32),
    ("IN_HW_TIMESTAMP", input_int::HW_TIMESTAMP as i32),
    ("IN_TARGET", input_double::TARGET as i32),
    ("IN_FEEDFORWARD", input_double::FEEDFORWARD as i32),
    ("IN_WRENCH_BIAS", input_double::WRENCH_BIAS as i32),
    ("IN_REFLEX_THRESHOLD", input_double::REFLEX_THRESHOLD as i32),
    ("IN_CONFIG_PAYLOAD", input_double::CONFIG_PAYLOAD as i32),
    (
        "OUT_CMD_TIMESTAMP_ECHO",
        output_int::CMD_TIMESTAMP_ECHO as i32,
    ),
    ("OUT_STALE_COUNT", output_int::STALE_COUNT as i32),
    ("OUT_REFLEX_FIRED", output_int::REFLEX_FIRED as i32),
    ("OUT_APPLIED_CMD_TYPE", output_int::APPLIED_CMD_TYPE as i32),
    ("OUT_OVERRIDE_STEPS", output_int::OVERRIDE_STEPS as i32),
    ("OUT_OVERRIDE_TYPE", output_int::OVERRIDE_TYPE as i32),
    ("OUT_CYCLE_OVERRUNS", output_int::CYCLE_OVERRUNS as i32),
    ("OUT_CONTRACT_VERSION", output_int::CONTRACT_VERSION as i32),
    ("OUT_CONFIG_ACK_SEQ", output_int::CONFIG_ACK_SEQ as i32),
    ("OUT_CONFIG_RESULT", output_int::CONFIG_RESULT as i32),
    ("OUT_FLAGS", output_int::FLAGS as i32),
    (
        "OUT_GRIPPER_CMD_TIMESTAMP_ECHO",
        output_int::GRIPPER_CMD_TIMESTAMP_ECHO as i32,
    ),
    ("OUT_GRIPPER_ACTUAL", output_int::GRIPPER_ACTUAL as i32),
    ("OUT_GRIPPER_TARGET", output_int::GRIPPER_TARGET as i32),
    ("OUT_GRIPPER_OBJECT", output_int::GRIPPER_OBJECT as i32),
    (
        "OUT_GRIPPER_IN_MOTION",
        output_int::GRIPPER_IN_MOTION as i32,
    ),
    ("OUT_CMD_FLAGS_ECHO", output_int::CMD_FLAGS_ECHO as i32),
    (
        "OUT_GRIPPER_CALIBRATED",
        output_int::GRIPPER_CALIBRATED as i32,
    ),
    (
        "OUT_GRIPPER_OPEN_COUNTS",
        output_int::GRIPPER_OPEN_COUNTS as i32,
    ),
    (
        "OUT_GRIPPER_CLOSED_COUNTS",
        output_int::GRIPPER_CLOSED_COUNTS as i32,
    ),
    (
        "OUT_CONTACT_DURATION",
        output_double::CONTACT_DURATION as i32,
    ),
    ("OUT_REFLEX_DURATION", output_double::REFLEX_DURATION as i32),
    ("OUT_EXECUTED_CMD", output_double::EXECUTED_CMD as i32),
    ("OUT_FILTERED_WRENCH", output_double::FILTERED_WRENCH as i32),
    ("CMD_STOP", cmd_type::STOP),
    ("CMD_SPEEDJ", cmd_type::SPEEDJ),
    ("CMD_SPEEDL", cmd_type::SPEEDL),
    ("CMD_SERVO_J", cmd_type::SERVO_J),
    ("CMD_SERVO_L", cmd_type::SERVO_L),
    ("CMD_WRENCH", cmd_type::WRENCH),
    ("CMD_ADMITTANCE", cmd_type::ADMITTANCE),
    ("CMD_CONFIG", cmd_type::CONFIG),
    ("EXEC_YIELD", cmd_type::EXEC_YIELD),
    ("BLOCK_PAYLOAD_TCP_GRAVITY", block::PAYLOAD_TCP_GRAVITY),
    ("BLOCK_FORCE_DETECTION", block::FORCE_DETECTION),
    ("BLOCK_ADMITTANCE", block::ADMITTANCE),
    ("BLOCK_LIMITS", block::LIMITS),
    ("BLOCK_TEST_INJECTION", block::TEST_INJECTION),
    ("BLOCK_WRENCH_DEADBAND", block::WRENCH_DEADBAND),
    ("RESULT_OK", config_result::OK),
    ("RESULT_UNKNOWN", config_result::UNKNOWN),
    ("RESULT_NOT_ALLOWED", config_result::NOT_ALLOWED),
    ("RESULT_INVALID", config_result::INVALID),
    ("FLAG_TARE", flags::TARE),
    ("FLAG_GRIPPER_CALIBRATE", flags::GRIPPER_CALIBRATE),
    ("FLAG_TARE_REFUSED", flags::TARE_REFUSED),
    (
        "FLAG_GRIPPER_CALIBRATE_REFUSED",
        flags::GRIPPER_CALIBRATE_REFUSED,
    ),
    ("REFLEX_COMMANDED", reflex::COMMANDED),
    ("REFLEX_SAFETY", reflex::SAFETY),
    ("REFLEX_ACTION_STOP", reflex::ACTION_STOP),
    ("REFLEX_ACTION_YIELD", reflex::ACTION_YIELD),
    ("OVERRIDE_WATCHDOG", override_type::WATCHDOG),
    ("OVERRIDE_UNREACHABLE", override_type::UNREACHABLE),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn in_range(r: usize) -> bool {
        (FIRST..END).contains(&r)
    }

    #[test]
    fn layouts_fit_the_upper_range() {
        for r in input_int::SENT
            .chain(output_int::READ)
            .chain(output_double::READ)
        {
            assert!(in_range(r), "register {r}");
        }
        for start in [
            input_double::TARGET,
            input_double::FEEDFORWARD,
            input_double::WRENCH_BIAS,
            input_double::REFLEX_THRESHOLD,
        ] {
            assert!(in_range(start) && in_range(start + 5));
        }
        assert_eq!(input_double::CONFIG_PAYLOAD + input_double::COUNT, END);
        for id in 1..=6 {
            assert!(block::len(id).unwrap() <= input_double::COUNT);
        }
        assert_eq!(block::len(7), None);
    }

    #[test]
    fn motion_doubles_do_not_overlap() {
        let starts = [
            input_double::TARGET,
            input_double::FEEDFORWARD,
            input_double::WRENCH_BIAS,
            input_double::REFLEX_THRESHOLD,
        ];
        for w in starts.windows(2) {
            assert_eq!(w[1], w[0] + 6);
        }
        assert_eq!(input_double::REFLEX_THRESHOLD + 6, END);
    }

    #[test]
    fn fixed_ints_never_overlap_config_ints() {
        for r in input_int::FIXED.chain([input_int::HW_TIMESTAMP]) {
            assert_ne!(r, input_int::CONFIG_BLOCK);
            assert_ne!(r, input_int::CONFIG_SEQ);
        }
    }

    #[test]
    fn script_constants_are_unique_and_match_the_table() {
        for (i, (a, _)) in SCRIPT_CONSTANTS.iter().enumerate() {
            for (b, _) in &SCRIPT_CONSTANTS[i + 1..] {
                assert_ne!(a, b);
            }
        }
        let get = |n: &str| SCRIPT_CONSTANTS.iter().find(|(k, _)| *k == n).unwrap().1;
        assert_eq!(get("IN_CMD_TYPE"), 25);
        assert_eq!(get("IN_REFLEX_THRESHOLD"), 42);
        assert_eq!(get("OUT_CMD_FLAGS_ECHO"), 40);
        assert_eq!(get("CONTRACT_VERSION"), CONTRACT_VERSION);
    }
}
