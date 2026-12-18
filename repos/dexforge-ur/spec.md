# UR arm driver spec (dexhal driver in `dexforge-ur`, for dexzero and dexforge)

Revision 7 reworks the register contract again (B3, D8, B4, C3, C10), marked **[r7]**:
- Per-axis reflex thresholds move to doubles 42–47 on every motion command. Block 3 is retired.
- Reflex frame rotation moves into the force-detection block (2).
- Tare FT and gripper calibration become bits in the fixed int 31, echoed in output int 40. Block 6 is retired.
- Gripper open/closed counts are no longer sent at runtime. They come from the manifest.

Revision 6 reworks the register contract (B3, D8), marked **[r6]**:
- Payload, TCP and gravity become one standstill-only block.
- Tare moves into the force-detection block.
- The reflex action and watchdog limit get fixed int registers.
- `cmd_timestamp` becomes a wrapping µs int, so admittance gains and frame fit in one block and nothing is staged.
- The gripper registers are renumbered, and calibration counts are restored through a config block.
- `rqcontrol.script` changes accordingly.

Revision 5 added D8, multiplexing the RTDE registers between motion commands and a config command. As a result, B3 was rewritten to fit the real 24–47 register range, and C6, B2, B4 and WI-23/26–29/31/32/34/38 were updated. These changes are marked **[r5]**.

Revision 4 restructured r3 into three parts and reconciled them with the review decisions:
- **Part A** — what the driver must do, independent of dexware.
- **Part B** — how dexware's implementation is ported or rewritten to get there.
- **Part C** — the numbered work items.

Work items are renumbered; a mapping from the r3 numbers is at the end of Part C.

---

# Part A — UR driver: goals, features and design

## A1. Goals

A UR arm under dexzero and dexforge should behave as a "smart arm" in the dexzero.md §1 sense: the controller does the fast things and the host does the planning.

- **G1. Interruptible tracking.** The arm follows a continuously replaced reference (dense or sparse) and never runs a blocking move. Any cycle can retarget, stop or switch mode.
- **G2. Immediate force response.** The controller detects contact and runs reflexes on its own 2 ms loop, without the host in the loop.
- **G3. Native compliance.** Admittance (M-D-K in a task frame, with an optional wrench bias) also runs on the controller's 2 ms loop. Host compliance stays available as a fallback.
- **G4. A measurable contract.**
  - Every state sample says which command it reflects.
  - Every controller-side override (reflex, protective stop, speed scaling) is visible to the kernel.
  - No event is lost, even when a state frame is.
- **G5. End effector.** Robotiq 2F grippers in SI units, as a static per-variant capability.
- **G6. Multi-model.** One driver implementation for all e-series models (CB3 optional), with per-model kinematics and dynamics data only.
- **G7. Safe lifecycle.** Connecting and disconnecting are idempotent and cause no surprise motion: no gripper motion, no brake cycling, no automatic reconnect.

Non-goals:
- Safety-rated behavior. UR's safety configuration stays the safety layer; script reflexes are a functional layer.
- UR `force_mode()` (see D4).
- PolyScope X, until it is verified.

## A2. Architecture

```
dexzero kernel ──(CoreCommand / CoreState)──► UR plugin (UrDriver<Model>, one thread per arm)
   UR plugin ──RTDE 30004── output recipe 500 Hz (125 Hz CB3) + input registers (versioned register contract)
   UR plugin ──30003────── load no_op.script, then main.script (urcontrol + optional rqcontrol), constants injected
   UR plugin ──29999────── Dashboard: remote-mode check, power on, brake release, unlock protective stop
   main.script ──63352──── Robotiq gripper (rqlib socket), thread inside main.script (gripper variants only)
```

Crate layout in `dexforge-ur`:
- **`src/ur/`** is shared by all models: RTDE, Dashboard, script loader, register contract, the generic `UrDriver<M: UrModel>`, state and command mapping, gripper conversion, and loading a saved model file (`model=<path>`).
- **`src/drivers/<model>/`** holds model data only: generated kinematics, dynamics and IK, the URDF and tests.
- **Manifests and plugins** come one per variant (`<model>[_<end effector>]`).

## A3. Features

| Area | Feature |
|---|---|
| Motion modes | `JointPos` (servo with velocity feedforward), `JointVel`, `CartesianPose` (servo with twist feedforward), `CartesianTwist`, `CartesianWrench` (zero-stiffness admittance with a wrench bias), `CartesianAdmittance` (native M-D-K) |
| Reference rate | Dense (500 Hz) or sparse waypoints (about 100–125 Hz) interpolated in the script; chosen per deployment (D1) |
| Force | Contact detection; per-axis reflexes STOP, YIELD and RETRACT in a reflex frame; latched reporting; native tare |
| State | Joint and TCP state, raw wrench, command echo, speed scaling, reflex and contact flags, standard fault codes, a `diag.*` block |
| Configuration | Native payload, TCP, gravity and tare, applied through an acknowledged register handshake |
| Gripper | Robotiq 2F width, speed and force in SI units; calibrated count mapping; object detection |
| Lifecycle | Dashboard-based power on and brake release on demand; safe hold on disconnect; `clear_faults` |
| Watchdogs | Script watchdog on command freshness, plus the RTDE input watchdog |

## A4. Contract decisions (dexhal and dexzero)

**C1. Command timestamp and echo.**
- `CoreCommand.cmd_timestamp` is set by the kernel. It is the kernel-clock time at which the reference applies, and it is strictly increasing.
- The driver passes it through unchanged. The script uses it for exactly three things:
  - **Watchdog:** a change of the value counts as a fresh command.
  - **Echo:** `CoreState.cmd_timestamp_echo` reports the newest value applied when the sample was produced.
  - **Interpolation timing:** in waypoint mode, segment durations come from differences between timestamps (D1).
- The kernel uses the echo to measure the round trip every cycle instead of inferring it with `find_by_time`.
- **Wire encoding** [r6]. On the wire (RTDE int register) the value is `floor(cmd_timestamp·10⁶) mod 2³¹`: a non-negative µs counter that wraps about every 35.8 min.
  - **Echo.** The driver keeps a small ring that maps each wire value it sent to the exact `f64` `cmd_timestamp`, and rebuilds `cmd_timestamp_echo` from it. An echo that isn't in the ring is reported as NaN.
  - **Uniqueness.** Within the ring, values are unique because kernel ticks are at least 1 ms apart.
  - **Differences in the script.** The script takes timestamp differences as `d = a − b; if d < 0: d = d + 2³¹`. Both values are in [0, 2³¹), so the subtraction can't overflow.
  - **Why µs rather than ms.** ms would also tell ticks apart, but µs gives waypoint interpolation sub-ms segment timing.
- NaN rules:
  - NaN in the command: the driver substitutes a stamp from the host clock (C13).
  - NaN in the state: no echo is supported.
- **Gripper.** `CoreState.gripper_cmd_timestamp_echo` is the same echo for the gripper command path (NaN without a gripper).

**C2. Promoted state fields** (dexhal contract 0.4, WI-40; clock fields renamed in 0.5). These are first-class `CoreState` fields because control, recording or sensor fusion needs them. They are not diagnostics:
- `receive_time`: the host-clock time (C13) at which the driver received the hardware sample. `hw_timestamp` is the hardware (controller) time, so both are kept on every packet. The kernel maps `hw_timestamp` onto the host clock and writes `timestamp` (dexhal item 63); the driver leaves `timestamp` `NAN`. dexzero aligns arm states with camera frames on `timestamp`.
- `cmd_timestamp_echo` and `gripper_cmd_timestamp_echo` (C1).
- `speed_scaling`: the 0–1 fraction of commanded speed the controller is actually applying, covering the pendant slider and reduced mode; NaN when unknown.
- `override_code`: why the controller is not following the command this sample (`dexhal::math::contract::wire::override_code`): 0 none, 1 reflex, 2 safety limit, 3 watchdog, 4 unreachable. NaN when unsupported.
- `wrench_valid`: 1 when `wrench` is trustworthy for control, 0 when it is not (on UR: after a payload/TCP/gravity change until the next tare), NaN when unknown. It is separate from `override_code` because it describes the sensor, not the motion.

Everything else goes into diagnostics (C9).

**C3. Reflex semantics.**
- **Disabled.** A NaN `reflex_action_code` means no native reflex. A NaN threshold component disables that axis. `in_contact` is still reported either way.
- **Reflex frame.** The kernel sends `reflex_frame` (or reuses `task_frame`) in config block 2 [r7], applied only at standstill. The controller rotates the *wrench* into that frame and compares it per axis, so the kernel no longer rotates or `abs`-es a threshold box.
- **Reflex latch codes** (script register int 26; the driver reports `native_reflex_fired` = 1 for codes 1 and 2, as the contract has 0/1 only, and the code itself as `override_code`):

  | Code | Meaning |
  |---|---|
  | 0 | Armed or idle |
  | 1 | A commanded native reflex fired, and the controller has taken over motion |
  | 2 | A controller-internal protective force limit fired, not commanded by the kernel. It is treated as a reflex trigger and never as `CONTRACT_BROKEN` (with no reflex armed, dexzero raises `PROTECTIVE_STOP`). |

- **Latch.**
  - The first sample after takeover reports the code, and its `hw_timestamp` is the trigger time.
  - While latched, motion targets are ignored and the action keeps executing: STOP holds, YIELD stays compliant.
  - Response duration reported in `reflex_response_duration`.
- **Acknowledge.** The latch clears after one command with `control_mode` Idle or a NaN reflex action. dexzero already sends that when it aborts with `reason=REFLEX`. On UR the reflex action has a dedicated register that is valid in every packet, config cycles included (B3), so the acknowledgement is never delayed. [r6]
- **Re-arm.** Triggers are level-based: a new command that starts above threshold fires again at once. Leaving contact takes a reflex-free command or RETRACT.
- **Actions:**
  - **STOP:** stop and hold.
  - **YIELD:** zero-stiffness admittance (D4).
  - **RETRACT:** native STOP, and the kernel plans the retract.

**C4. A single wrench pipeline.**
- **One bias authority.** `tare_wrench_native()` uses the `Applied` / host-fallback pattern. A native tare calls `zero_ftsensor()` in the script, and the kernel resets its own bias.
  - There is no startup tare.
  - Without native tare, native reflexes are disabled.
- **The same conditioning on both sides.** The script and the kernel `Conditioner` both use a per-axis EMA with the same `compliance.native_filter_tau`, declared in the manifest. Neither models inertia.
- **Payload must match.** Native reflexes require native payload, because `actual_TCP_force` gravity compensation uses the PolyScope payload.

**C5. Delivery of state frames (nothing lost).** dexhal item 64 (thin drivers).
- **Events can't be lost.** Reflex and fault flags are latched (C3), and contact duration accumulates in the controller.
- **Batch reads.** `read_states(buffer, deadline)` returns every sample received since the last call, oldest first, up to the buffer's capacity (manifest `latency.max_batch`); dexzero ingests them all into its k-deep history. The driver runs no thread: the socket receive buffer is the queue. Packets the controller never delivered show as `hw_timestamp` gaps (`diag_link[1]`).
- **Timing.** Manifest `latency.timing`: `kernel_clock` (default; the kernel keeps its own timer and drains without blocking) or `state_paced` (UR: `read_states` blocks up to the deadline for the next sample, and dexzero ticks on its arrival).
  - Each arm has its own executor thread, so this is compatible with multiple arms (D3).
  - Frames are then lost only on a kernel overrun, which is counted.

**C6. Limits.**
- The kernel owns limits.
  - Manifest limits are tightened per command (`speed_limit` / `accel_limit`, which already exist) or per session (sticky, a dexzero feature).
  - Widening beyond the manifest is not allowed.
- The script has only backstop clamps. They are at least as wide as the active kernel limits, so the script never silently clips a valid reference. [r5] The clamps can be changed at runtime through the limits config block (D8): the driver sets them from the manifest at connect, and updates them when session-level limits change.
- `speed_scaling < 1` is handled by the kernel: it either time-scales the reference or faults.

**C7. Faults.** dexhal adopts the standard `fault_code` set:
- 0 none
- 1 fault
- 2 protective stop
- 3 emergency stop
- 4 disabled
- 5 contract broken
- 6 comm lost

The UR mapping:

| UR condition | Code |
|---|---|
| Protective stop | 2 |
| E-stop | 3 |
| Not powered or brakes engaged | 4 |
| Script stopped or watchdog fired | 6 |
| Wrong register-contract version | 5 |

**C8. Lifecycle.**
- **Dashboard only.** On UR, power on, brake release and power off exist only through the Dashboard or the pendant, and e-series needs remote-control mode for them. "Engage brakes" means arm power off.
- **`connect`** is idempotent. It powers on and releases the brakes only if the arm isn't `RUNNING`, refuses when the safety mode isn't normal, and every step has a timeout.
- **`disconnect`** stops motion and the script and leaves the arm powered and holding ("safe hold"). Power off is opt-in, through the manifest's `lifecycle.disconnect_power_off`.
- **No automatic behavior.** Nothing reconnects automatically, and lifecycle actions never move the gripper.

**C9. Diagnostics.**
- A standard named `aux` block rather than a new wire struct. As implemented:
  - `diag_override[2]`: applied command type, override steps
  - `diag_link[3]`: stale cycles, dropped RTDE samples (controller timestamp gaps), cycle overruns
  - `diag_executed_cmd[6]`, `diag_filtered_wrench[6]`
  - `diag_contact[2]`: contact duration, reflex latch duration
  - `joint_temp[n]`, `joint_current[n]`
  - `diag_config[4]`: register-contract version, config ack seq, result, command-flags echo
  - `diag_mode[2]`: raw UR `robot_mode` and `safety_mode` (`CoreState::robot_mode` holds the canonical dexhal mode)
- Anything control or recording depends on is promoted to `CoreState` instead (C2).
- NaN where a field isn't supported.
- Recorded and exposed by dexzero, never used for control.

**C10. Gripper.**
- **SI units only.** The driver converts to and from Robotiq counts using per-variant constants and the calibrated `open`/`closed` counts:

  | Quantity | Conversion |
  |---|---|
  | Width | `max_width·(closed − pos)/(closed − open)` |
  | Speed | 20–150 mm/s → 0–255 |
  | Force | 20–235 N → 0–255, a target only |

- **Endpoints.** A target ≥ `max_width` maps to `open`, and ≤ 0 maps to `closed`.
- **Hold.** NaN means hold the last value.
- **Measured force.** The state's `gripper_force` is the measured force, which is NaN for a Robotiq.
- **Static presence.** Presence and model are fixed per manifest variant. `connect` fails if the declared gripper is missing.
- **Calibration** is explicit, through a vendor command, and runs only on request — never at connect.
  - The counts come from the manifest's gripper section and are loaded into the script as constants. Nothing is persisted or restored at runtime. [r7]
  - Commands are rejected while the gripper is uncalibrated (`open == closed`).

**C11. Kinematics.**
- DH is static per model: generated from UR's published description files and baked in at codegen time.
- Per-robot calibration comes from a saved model file (`tools/fetch_ur_model.py`): the controller's calibrated DH table (primary interface, KinematicsInfo) is installed through `set_calibration`. The analytic IK seeds, and dexhal refines on the calibrated chain. UR's standard-DH base and flange frames are the driver's, so no frame adapter is needed (`controller_dh_is_the_plugin_flange`).
- No runtime-parametric IK.

**C12. Plugins.** `PluginDriver::create_math()` takes no config, so either:
- each variant is its own cdylib, or
- `create_math(config)` is added, so one plugin can serve all models.

**C13. Host clock** (plugin ABI v5, WI-40).
- **One timebase.** Every host-side time is on the `time.perf_counter` timebase: seconds from a monotonic, high-resolution, system-wide clock (QueryPerformanceCounter on Windows, `CLOCK_MONOTONIC` on Linux). Python (`time.perf_counter()`), the kernel and every driver in the same host therefore agree.
- **Delegate.** The `no_std` core can't read a clock and keeps `forbid(unsafe_code)`, so the host passes the clock in: `dexhal::math::contract::HostClock = extern "C" fn() -> f64`. `dexhal_plugin::perf_counter` is the implementation (the clock's only FFI); `driver_create(config, len, clock, out)` carries it across the plugin boundary, and `Plugin::create_driver` passes `perf_counter` by default (`create_driver_with_clock` for tests or another timebase).
- **Use in the UR driver.** `read_states` stamps each packet with the time of the socket read that completed it (`receive_time`). The driver forwards the kernel's `CoreCommand::cmd_timestamp` to the script (stamping the clock when it is `NAN`, and for config and connect sends) and echoes it unchanged; the echo ring and the stale check use the same clock. A host clock never goes backwards, and the driver forces wire stamps to be strictly increasing (a repeated µs stamp is bumped on the wire only).
- **Clock mapping.** The kernel maps the controller clock to the host clock (rate and offset) with `dexhal::math::clock_sync` (dexhal item 63, contract 0.5). Waypoint segments are scheduled on the controller clock from the command's `hw_timestamp` (WI-39).

## A5. Control design decisions

**D1. Dense stream versus sparse waypoints ("smart mode").**

One script supports both. The deployment picks the mode with manifest `control_freq_hz` and the kernel configuration:
- **Dense mode (500 Hz).** The kernel streams `target_q`/`target_qd` every 2 ms, and the script servos with feedforward.
- **Waypoint mode (about 100–125 Hz).** The kernel streams time-stamped waypoints. The script runs one-waypoint-buffered cubic Hermite segments, at 500 Hz. Each segment ends one waypoint period after its command's `hw_timestamp` (int 34, controller clock), so durations come from `hw_timestamp` differences and host-side jitter or clock-rate mismatch can't move the lead (deviation 7).

| Criterion | Waypoint mode compared with dense |
|---|---|
| Responsiveness | Slightly worse: one extra waypoint period (about 8–10 ms). Small next to a 10–90 Hz policy. |
| Accuracy and precision | The same for smooth references; worse for high-bandwidth references. |
| Robustness | Better: it tolerates host and network jitter, so the host doesn't need to be real-time. |
| Force (keeping contact while tracing) | Not decided by the rate. Native admittance runs at 2 ms in both modes. Host admittance is weak in dense mode and unusable in waypoint mode. |

**Conclusion.** Native admittance (D2) is the core requirement. Waypoint mode is a deployment option, not a goal in itself.

**D2. Native admittance in the script.**
- **Law.** A per-axis M-D-K integrator in `task_frame`, driven by the conditioned wrench plus `target_wrench`. `target_wrench` is dexhal's `F_virt`, the wrench the arm applies. In free air the arm deflects along it by F/K, and an equal external push cancels it. The driver sends `-target_wrench` as the script's bias register, and the script subtracts it. Its deflection is added to the servo target.
- **Gains.** Per-axis gains come from registers.
- **Wrench mode.** `CartesianWrench` is the same law with K = 0.
- **Interim law.** Until M-D-K is implemented, dexware's damper law applies (velocity = gain · deadband(F)), and `native.cartesian_admittance` stays false, so dexzero uses its host routes.
- **Why native.** The host admittance loop (`(n_s + n_c + 1)/f` ≈ 8 ms) limits K/M. UR's current-based joint torques make torque-residual sensing poor.

**D3. Joint-space versus Cartesian commands.**
- **IK cost doesn't depend on the command space.** Cartesian admittance needs one `get_inverse_kin` per cycle while it is active, whichever space the command is in.
- **What joint commands still buy:**
  - no mismatch between kernel and controller IK
  - no branch flips
  - zero IK cost while compliance is off
- **Both servos stay.**
  - Joint servo (30): used without Cartesian compliance.
  - Cartesian servo (31): `get_inverse_kin` with `qnear = q`, joint wrap, a one-cycle step from the actual pose of feedforward plus correction (D5), with translation and rotation corrected and speed-limited independently, so an error in one never scales the other's feedforward. The kernel sends it while Cartesian compliance is active.
- **No joint-only script.**

**D4. Never use UR `force_mode()`.**
- **Why.** Entering or leaving it forces a stop and causes a click and shake.
- **What to use instead.** Every compliant behavior (admittance, wrench/guiding, YIELD) runs on the speed-control path (`speedj` plus velocity-from-force), so the arm is never in force mode. Cartesian velocities are converted to joint velocities through the controller IK rather than `speedl` (deviation 8).
- **Cost.** Wrench tracking is only as good as the admittance law, not UR's internal force loop. That's enough for light contact; it's no substitute for precise force regulation.
- **`freedrive_mode()`** isn't used either, until hardware shows it switches in without a stop.

**D5. Servo law with feedforward.**
- **Law.** `v = target_qd + corr(target_q − q)`, where `corr` is the `sqrt(a·e)` law with a linear region near zero, capped by the acceleration limit.
- **Filtered error.** `corr` acts on an EMA of the error (vendor `servo_filter_tau`, default 10 ms; reset on a mode change). Unfiltered, the measured position's sensor noise and the arm's own ~60 Hz vibration fed back at the full gain (`servo_gain`, default 20) and kept the arm vibrating in every position mode. The feedforward does the tracking, so the filter adds no lag to a smooth reference. The Cartesian servo applies the same law to translation and rotation separately (D3).
- **Why feedforward.** Without it, a ramp at speed `v` lags by `v²/a` (about 0.2 rad at 1 rad/s and 5 rad/s²). That breaks the kernel's fixed-delay assumption, shows up as tracking error, and gives a false residual.

**D6. Multi-arm timing.**
- dexzero runs one executor thread and timer per arm. `sync.rs` shares only a start barrier and the min phase-rate bus.
- Both C5 options work. Under state pacing, the arms' phases drift apart by about 1 tick per 10 s at 500 Hz (100 ppm). §6 step arbitration then aligns ticks by `state.timestamp` instead of by tick index.

**D7. Watchdogs.**
- **Script watchdog.** It counts cycles without a change of `cmd_timestamp`, and stops at the limit in the fixed watchdog register (B3). The default is 250 cycles (500 ms) = `hardware_watchdog_ms`. Because the kernel timestamp is unique per tick, this is a true link watchdog. The limit is valid and changeable in every packet.
- **RTDE input watchdog.** Also armed, where the controller version supports it.

**D8. Register multiplexing: motion commands and config commands.** [r5]

*Why multiplex.* RTDE exposes only 48 input doubles and 48 input ints (0–47).
- To coexist with fieldbus/PLC users of the lower range, the driver uses the upper range 24–47, as dexware does. That leaves 24 doubles and 24 ints.
- One cycle can't carry the motion target, feedforward and wrench bias, and also the reflex parameters, admittance gains, task frame, payload, TCP, gravity, limits and detector parameters.

*The approach.* `cmd_type` selects how the payload registers are read:
- **[r6] Fixed int registers, valid in every packet whatever the command type:**
  - `cmd_timestamp`, as a wrapping µs integer (C1)
  - `cmd_type`
  - the gripper ints
  - the reflex action
  - the watchdog cycles
  - the command flags: tare and gripper calibration requests (B3) [r7]
- **All 24 doubles are payload.** Motion and config both reinterpret the whole double range.
- **Motion commands** (0–50) carry only what changes every tick: the target, feedforward, wrench bias and the per-axis reflex thresholds [r7].
- **Config command** (`cmd_type` 90): the doubles and a few ints are reinterpreted as one config block, selected by a block id and carrying a sequence number. Block layout is in B3.

*Why these fields are fixed.*
- **Reflex action.** The kernel can enable, disable or acknowledge a reflex in any cycle, including a config cycle, with no scheduling delay. The latch acknowledgement (C3) never waits on the config queue.
- **Watchdog cycles.** The watchdog limit stays valid and changeable whatever command type is being sent.
- **Command flags.** A tare or calibration request is an edge on a fixed bit, so it is seen on any cycle and doesn't wait for the config queue. The standstill gate still applies. [r7]

*How the script handles a config cycle:*
- **Motion continues.** A config cycle is not a motion command, so the active motion mode keeps running on its last targets:
  - Dense mode extrapolates `target_q += target_qd·dt` for that cycle.
  - Waypoint mode continues its segment; segment timing uses only the timestamps of motion packets.
  - Idle stays idle.

  The motion target is at most one cycle stale. The reflex thresholds keep their last values, because doubles 42–47 carry block payload on a config cycle. [r7]
- **Fixed registers.** A config cycle counts as fresh for the watchdog, because its `cmd_timestamp` changed. The timestamp is echoed, and the reflex action and watchdog cycles are applied, as on any cycle.
- **Atomic apply.** The block is applied at the start of the cycle, before the force pipeline, so it takes effect within that cycle and atomically (one RTDE packet). [r6] Each block fits in one packet, so nothing is staged and there is no commit.
- **Standstill gating.** Blocks marked "standstill" (B3) are accepted only when every `|actual_qd|` is below the injected `STANDSTILL_EPS` and the active command is Idle or a position hold. Otherwise they are nacked with 2.
- **Ack or nack.** The script reports `config_ack_seq` and `config_result`:
  - 0 OK
  - 1 unknown block
  - 2 not allowed now (mode or motion)
  - 3 invalid values

  A nack never changes the active configuration.

*How the driver schedules config:*
- **What becomes config:**
  - the dexhal native setters: `set_payload_native`, `set_tcp_offset_native` and `set_gravity_native` go to block 1; `tare_wrench_native` sets command flag bit 0 [r7]; `set_wrench_deadband_native` goes to block 6
  - vendor commands: limits, detector parameters, test injection
  - *slow* `CoreCommand` fields: the reflex frame (block 2) and the admittance M/D/K and `task_frame` (block 4). The driver keeps a shadow copy of what it last sent and emits a config block only when these change (bitwise compare, NaN-safe). Because dexzero rewrites them every tick, that diff is what keeps them off the motion registers. The reflex thresholds are not in this group: they ride on every motion command. [r7]
  - The reflex action is not among them; it goes in its fixed register on every write.
- **Setters during motion.** The driver checks standstill against the latest state before queuing a standstill-gated setter, and returns an error at once if the arm is moving. The script's check is the backstop.
- **Order.** A config block a motion command depends on (new reflex frame, new admittance parameters) is sent *before* that command's first motion packet.
  - The first target of the new command is therefore one cycle late, which the kernel sees through the echo.
  - The reflex action for the new command is sent together with that config block, in its fixed register, so the action never runs against stale thresholds.
- **Rate cap.** While a motion mode is active, at most one config cycle in every two, so motion is never more than one cycle stale. Idle/stop always preempts queued config.
- **Typical latency.** [r6] Every change, including a full admittance change (gains plus frame), takes a single config cycle, about 2–4 ms.
- **Setter results.** A setter returns `Applied` once its block is queued. The ack is reported in `diag.config_ack_seq`. A nack of a kernel-originated block is a contract violation, so it raises `fault_code` 5. Vendor-command nacks are returned as errors.
- **Connect.** At connect, the full configuration is sent as config commands before the first motion command:
  1. payload, TCP and gravity
  2. force detection, with tare
  3. limits

  The reflex action is −1 from the start. Load-time injection is kept only for things that can never change at runtime (B4).

*Alternatives rejected:*
- **Multiple RTDE input recipes** don't add registers. A second packet in the same controller cycle overwrites the first before the script reads it.
- **Secondary-interface programs (port 30002)** interrupt the running main script.
- **Fixed per-function registers** would need about 70 doubles.

## A6. Constraints and risks

- **Script cycle budget is 2 ms.**
  - Watch IK, M-D-K and interpolation cost; count overruns in `diag.cycle_overrun`.
  - Hardware must show zero overruns with compliance active.
- **URSim has no usable force signal.** Add a test-only wrench-injection config block (D8), enabled by an injected constant that is false in production, so reflexes and admittance can be tested in simulation.
- **Register budget.** The upper range gives 24 input doubles and 24 input ints per cycle.
  - Doubles: motion commands use all 24, including the reflex thresholds in 42–47 [r7]. Config blocks use at most 24 (admittance uses exactly 24).
  - Ints: 8 are fixed (24–31) and 2 belong to the config header (32–33) (B3). [r7]
  - Any new per-tick field needs a spare motion int (32–47) or a fixed int. Anything slower goes into a config block. [r7]
- **Remote-control mode is required on e-series** for Dashboard power commands. `connect` checks it and fails clearly.
- **Minimum PolyScope version.** Pin a minimum PolyScope 5 version, chosen in testing, for the register range, the `rtde_set_watchdog` support and the RTDE recipe fields.
- **CB3.** It runs at 125 Hz, which needs `TIME_SLICE` injected. Support it or drop it explicitly.
- **One source for the register map.** The script constants and the Rust table come from one source, checked by a test.
- **The gripper script is hardware-tested.** Changes to it are limited to register renumbering, the int timestamp and calibration on request (B4). Verify them on hardware.

---

# Part B — Porting dexware

## B1. What dexware has

Sources (the dexware repository, `dexware/arm/ur`):
- **Python:** `connection.py` (RTDE, script upload), `arm\robot.py` (server loop, command and state), `arm\data.py`.
- **Scripts:** `realtime\{urcontrol, urcommon, rqcontrol, rqlib, main, no_op}.script`.
- **Register map:** `realtime\config.xml`.

How it runs:
- **Loop pacing.** robot.py's server loop is paced by the RTDE state stream. It writes a command every 2 ms, even when the command is unchanged. Goals change at up to about 90 Hz (spacemouse teleop, gated by the RealSense camera).
- **The script.** `urcontrol.script` recomputes `ur_movej`/`ur_movel`/`ur_speedj`/`ur_speedl` from the current state every cycle. These are proven interruptible tracking servos.
- **Admittance.** Velocity-from-force: a damper only, in base or TCP axes, with a radial deadband.
- **Contact and reflexes.** Contact detection and responses: yield, backoff, stop, disabled. Plus a force safety stop.
- **Gripper.** A Robotiq thread (`rqcontrol.script`) shares the input timestamp.
- **Cmd 40** is `speedl(0)` plus velocity-from-force. dexware never calls `force_mode()`.

## B2. Disposition

| dexware component | Disposition | Target |
|---|---|---|
| `connection.py` RTDE client | Rewrite in Rust | `src/ur/rtde` (C5 delivery, drop counting, watchdog) |
| Script upload, `no_op` handshake | Rewrite | `src/ur/script` (constant injection, contract-version check) |
| No Dashboard use | New | `src/ur/dashboard` (C8) |
| robot.py server loop | Replaced by the dexzero executor | The driver is a plain `ArmDriver` |
| robot.py command and state mapping | Rewrite | `src/ur/command`, `src/ur/state` (C1–C3, C7, C9) |
| `config.xml` register map | Revise into contract v2 | `src/ur/registers` plus generated script constants (B3) |
| `urcontrol.script` dispatch and servos | Keep the structure, modify | Feedforward (D5), Cartesian fixes (D3), watchdog key (D7), waypoint mode (D1) |
| `urcontrol.script` admittance | Keep as the interim law, then replace | M-D-K (D2) |
| `urcontrol.script` contact and reflexes | Rewrite the logic | Per-axis EMA, reflex frame, latch codes (C3, C4) |
| `urcontrol.script` safety stop | Modify | Report as code 2; no auto-resume |
| Payload-inertia hack, startup `zero_ftsensor()` | Drop | C4 |
| `urcommon.script` helpers | Keep | `joints_sub` wrap etc. |
| `rqcontrol.script` and `rqlib.script` | Keep, with small changes | Register renumbering, int timestamp, calibration on request (B4) |
| `main.script` | Keep | Assembled per variant (gripper thread only on gripper variants) |
| Python gripper conversions | Rewrite in the driver | C10 |
| `ArmLimits` per command (double 25–28 every cycle) | Move to config | Kernel limits, and script backstops through the limits config block (C6, D8) |
| Reflex and admittance fields per cycle (double 35–46, int 28–30) | Split | Reflex action, watchdog limit and tare/calibrate requests go to fixed ints; per-axis thresholds go to double 42–47 on motion commands; reflex frame and admittance go to config blocks sent on change (D8) [r7] |

## B3. Register contract v3

- **Versioned.** The script echoes the contract version.
- **Upper range only (24–47)**, multiplexed by `cmd_type` (D8). [r5]
- **Fixed ints grouped at the bottom of each range.** [r6] All fixed ints sit in one contiguous block (24–31), gripper included. [r7] The gripper outputs are compacted after the counts are removed. `rqcontrol.script` is updated to match (B4).
- **Integer timestamp.** [r6] `cmd_timestamp` and its echoes are wrapping µs integers (C1). That frees every input double for payload.
- **v3 (WI-39)** adds `hw_timestamp` (int 34), sent in every packet. It sits after the config ints so the v2 layout is unchanged.

Inputs: fixed ints, valid in every packet

| Register | Contents |
|---|---|
| int 24 | `cmd_timestamp`, µs mod 2³¹ (C1) |
| int 25 | `cmd_type`: 0 stop, 20 speedj, 21 speedl, 30 joint servo, 31 Cartesian servo, 40 wrench (K = 0 admittance), 50 Cartesian admittance (D2), 90 config |
| int 26 | reflex action: −1 disabled, otherwise the dexhal action code (C3). Also acknowledges the latch. |
| int 27 | watchdog limit in cycles. A value ≤ 0 means the injected default (250 at 500 Hz) (D7). |
| int 28 | gripper target position (counts) |
| int 29 | gripper speed (counts) |
| int 30 | gripper force (counts) |
| int 31 | command flags [r7]: bit 0 tare FT, bit 1 calibrate gripper (gripper variants only). Each acts on a 0→1 change. The host sets the bit, waits for the echo (output int 40), then clears it. A request refused because the arm isn't at standstill sets config result 2 and isn't applied. |
| int 34 | `hw_timestamp`: the controller time of the state the command was computed from, ms mod 2³¹ (UR reports it to the ms; the newest sample's when unset). Waypoint segments are scheduled from its differences (D1). |

Inputs: motion commands (`cmd_type` 0–50)

| Register | Contents |
|---|---|
| double 24–29 | `target_q`, or rotation-vector pose / twist |
| double 30–35 | `target_qd`, or twist feedforward |
| double 36–41 | wrench bias `-target_wrench` (modes 40 and 50; otherwise ignored) |
| double 42–47 | per-axis reflex thresholds (6) [r7]. A NaN component disables that axis (C3). Config cycles don't read them. |
| int 32–33, 35–47 | spare |

Inputs: config command (`cmd_type` 90)

| Register | Contents |
|---|---|
| int 32 | block id |
| int 33 | sequence number (wraps; echoed in the ack) |
| double 24–47 | block payload (up to 24 values) |
| int 35–47 | spare |

Config blocks (each fits in one packet, so nothing is staged):

| Id | Block | Payload | Flags (int 33) | Allowed when |
|---|---|---|---|---|
| 1 | Payload, TCP, gravity | mass, CoG (3), inertia (6), TCP pose as a rotation vector (6), gravity direction (3) = 19 → `set_target_payload`, `set_tcp`, `set_gravity` | — | Standstill. A change of wrench compensation should be followed by a tare (command flag bit 0, [r7]). Until it is, the script reports `diag.tare_pending`. |
| 2 | Force detection | filter tau, contact force and torque thresholds, safety force and torque limits, reflex frame rotation (3) = 8 | — | Standstill. Tare is command flag bit 0, not a block field [r7] |
| 3 | Admittance | M (6), D (6), K (6), `task_frame` pose (6) = 24 | — | Any mode; applied with no jump, keeping the integrator state |
| 4 | Limits (backstop clamps) | joint speed (6), joint accel (6), linear speed and accel, rotational speed and accel = 16 | — | Any mode |
| 5 | Test wrench injection | wrench (6), added to `get_tcp_force()` until cleared | — | Only if `TEST_INJECTION` is true; otherwise nack 1 |
| 6 | Wrench deadband | per-axis deadband (6, base axes): `sign(w)·max(|w| − db, 0)` on the filtered wrench before the bias in cmds 40 and 50; 0 (the script's start value) disables it | — | Any mode. Set by `set_wrench_deadband_native`; the driver resends a nonzero value at `connect` |

"Standstill" means every `|actual_qd|` is below `STANDSTILL_EPS` and the active command is Idle or a position hold; otherwise the script nacks with 2.

Outputs: ints

| Register | Contents |
|---|---|
| int 24 | `cmd_timestamp` echo (arm loop) |
| int 25 | stale count |
| int 26 | `native_reflex_fired` code |
| int 27 | applied `cmd_type` this cycle (90 on a config cycle) |
| int 28 | override steps |
| int 29 | override type: 0 none, 1 commanded reflex, 2 safety latch, 3 watchdog, 4 unreachable (the Cartesian target of this cycle has no controller IK solution near the actual joints; the arm holds; not latched) |
| int 30 | cycle overruns |
| int 31 | contract version |
| int 32 | config acknowledgement sequence |
| int 33 | config result: 0 ok, 1 unknown block, 2 not allowed now, 3 invalid values |
| int 34 | flags: bit 0 `tare_pending` |
| int 35 | gripper `cmd_timestamp` echo (the gripper thread's applied command) |
| int 36 | gripper actual position |
| int 37 | gripper target position |
| int 38 | gripper object detected |
| int 39 | gripper in motion |
| int 40 | command flags echo [r7]: bit 0 tare applied, bit 1 calibration applied. Set when the script has acted on the request. Cleared when the host clears the request bit. |
| int 41–47 | spare |

Outputs: doubles

| Register | Contents |
|---|---|
| double 24 | contact duration |
| double 25 | reflex response duration (time since the latch, C3) |
| double 26–31 | executed command |
| double 32–37 | filtered wrench |
| double 38–47 | spare |

**Where gripper calibration lives.** [r7] The `open`/`closed` counts come from the manifest's gripper section. The script loads them as load-time constants, so the runtime neither stores nor sends them. Command flag bit 1 reruns the existing calibration routine on the gripper thread. The new counts apply for the session. To make a new calibration permanent, update the manifest.

## B4. Script changes

**`urcontrol.script`:**
- **Load-time constants** (static only): `TIME_SLICE`, `TEST_INJECTION`, `STANDSTILL_EPS`, the default watchdog limit, waypoint mode, the contract version, the gripper `open`/`closed` counts from the manifest [r7], and safe default clamps used until the first limits block arrives. Everything that can change at runtime goes through config blocks or the fixed ints instead (D8). [r6]
- **Integer timestamp** [r6]. Read `cmd_timestamp` from input int 24 and echo it to output int 24. Do the wrap-safe difference (C1). `no_op.script` resets the echo to −1.
- **Watchdog.** Key it on the change of `cmd_timestamp` (D7).
- **Joint servo (30).** Feedforward (D5); keep `joints_sub` wrap handling.
- **Cartesian servo (31).** Twist feedforward, `qnear = q`, joint wrap, and independent translation and rotation correction and limiting (D3, D5).
- **Waypoint mode.** A one-segment Hermite buffer, selected by an injected constant (D1).
- **Wrench (40) and admittance (50).** Speed-control path only, never `force_mode()` (D2, D4).
- **Force pipeline.** Raw `get_tcp_force()` → per-axis EMA → rotate into the reflex frame (block 2) → per-axis threshold (double 42–47 of the motion command) → latched action (C3).
  - The radial 3 N / 0.5 Nm detector drives only `in_contact` and the contact duration.
- **Safety force limit.** Latch it as code 2 and remove the 50-step auto-resume.
- **Remove** the payload-inertia hack and the startup tare.
- **Config command (90).** Dispatch on block id; check standstill and mode gating; apply; write the ack and result. While handling it, continue the active motion mode on its last targets (D8). A second script is never uploaded. [r6]
- **Fixed ints on every cycle.** Apply the reflex action, the watchdog limit and the command flags whatever the command type. [r6, r7]
- **Command flags** [r7]. A 0→1 edge on bit 0 runs `zero_ftsensor()` at standstill, and clears `tare_pending`. A 0→1 edge on bit 1 starts the calibration routine on the gripper thread. Both are echoed in output int 40.
- **Count cycle overruns.**

**`rqcontrol.script`** (hardware-tested; changes kept small and mechanical) [r6]:
- **Registers.** Renumber them to B3: inputs int 28–30; outputs int 35–39. Read the shared timestamp from input int 24 instead of double 24, and echo it to output int 35 instead of output double 27.
- **Calibration on request.** Remove the top-level `if True:` calibration. The thread's `_open`/`_close` start from the manifest constants. When the script flags a request from command flag bit 1, the thread runs the existing calibration routine unchanged and keeps the new counts for the session. [r7]
- **Unchanged.** The polling loop, the single sync inside the Robotiq call, and object detection stay as they are. The socket calls block, so there is no busy loop. The known quirks are documented, not fixed.
- **Validate on hardware** before merging (WI-38).

## B5. dexware flaws not to port

1. **Connect retry doesn't retry.** `connect()` decrements `retries` once, sleeps, and carries on unconnected.
2. **E-stop can be refused.** `send_command(None)` raises "Must read states before sending" if a read is pending, so the stop isn't sent.
3. **The watchdog keys on a new goal timestamp**, not on link activity. A goal held for more than 0.5 s should stop the arm; confirm this on hardware. `Command.timestamp` defaults to 0 outside `robot.py.make_command`.
4. [Removed]
5. **Gripper calibration** runs at every connect and auto-reconnect and drops a held object. With no gripper attached it blocks the main script, and `connect` waits with no timeout.
6. **Unbounded recursive reconnect** reloads the script mid-task.
7. **Read-only mode and clock sync:**
   - Read-only mode leaves `_hw_clock_offset` as `None`, which crashes `make_state`.
   - The 4 ms clock-sync check can loop forever on a slow link.
   - `_read_raw` busy-spins on the host.
8. **`close()` leaves the script running** until its watchdog fires.
9. **`ur_movel` problems:**
   - no joint wrap
   - no `qnear` seed for the IK
   - rotation speed isn't limited when translation dominates
   - `w` can exceed 1
10. **Edge-triggered safety and contact responses.** Motion resumes into the obstacle after 50 steps, and the safety check uses the EMA, about 20 ms late.
11. **BACKOFF and STOP do nothing** when `response_duration` is 0, which is the default. BACKOFF only retraces 10 ms.
12. **The payload-inertia hack** uses mass only, no CoM, and finite differences, and depends on the controller version.
13. **Gain mismatch.** `BASE_ADMITTANCE_TORQUE` is 5 in the script but documented as 10.
14. **`get_capabilities` omits `JOINT_LINEAR`,** and `ur_movej` ignores admittance.
15. **Gripper reporting quirks** :
    - `in_motion` is never set for speed-0 commands
    - `grasp_force` is always 0
    - division by zero if `open == close`, on the Python side
16. **Smaller issues:**
    - `torques` actually holds amps
    - `cmd_length` is the stale count
    - `logging.basicConfig` runs at import
    - no recipe fallback for older controllers
    - the script cycle budget isn't monitored
17. **`TIME_SLICE` = 2 ms is hardcoded,** so the script is e-series only.
18. **The `cartesian_admittance` model mismatch.** dexware's law can't honor dexzero's Route 2 `CartesianAdmittance`:
    - It is a damper only, with no mass and no commanded stiffness.
    - Only base or TCP axes, not an arbitrary `task_frame`.
    - It has a deadband.
    - It has no `target_wrench`.

    So `native.cartesian_admittance` stays false until D2's M-D-K is in place.

## B6. Current state of `dexforge-ur`

- **Wrong model.** The model is the CB3 UR5 (`d1 = 0.089159`), while the 500 Hz manifest, the script and the README's URSim setup all mean a UR5e (`d1 = 0.1625`).
- **The manifest over-claims:**
  - `native.cartesian_admittance`
  - `payload`/`tcp_offset` while the methods return `NotSupported`
- **The manifest under-claims:**
  - wrench sensing
  - contact detection and reflexes
  - Cartesian twist and wrench modes
  - the hardware watchdog
- **Wrong or missing values:**
  - `has_static_inertials: true` contradicts dexzero's docs for UR
  - `sensing.torque` with no `torque_constants`
  - the latency is likely understated; measure it
- **Missing implementation:** the driver is a stub, and there is no transport, no plugin and no `cdylib`.
- **Verified, no issue:** the base and flange frames match the controller, and a test proves DH equals FK.

---

# Part C — Work items

Phases:

1. **Phase 1 (minimum viable).** Transport, lifecycle, joint modes in dense mode, state, watchdog, faults, plugin, UR5e. The only contract prerequisite is WI-1.
2. **Phase 2.** Native contact and reflexes, native tare and payload, the gripper, frame catch-up.
3. **Phase 3.** Cartesian modes, wrench mode, native M-D-K admittance.
4. **Phase 4.** Waypoint mode, more models, state pacing.

## Implementation status (dexforge-ur)

The shared driver is implemented in `rust/src/ur/`. Every model and variant uses the same `UrDriver<V: UrVariant, MAX>`. The models (`Ur5`, `Ur3e`) supply kinematics and manifests only, and there is one `cdylib` per variant in `plugins/`. The `io/` crate (`dexforge-ur-io`) holds the repo's only `unsafe` code: a safe `wait` on a socket (`poll` / `WSAPoll`). The RTDE socket stays non-blocking and waits there, because on Windows a timed-out `SO_RCVTIMEO` receive can hold arriving data for ~16 ms. Tested offline (`cargo test --workspace`) and against URSim 5.26 / UR5e (`cargo ursim`: the `ursim` test targets in `rust/tests/ursim/` and `plugins/ur5/tests/ursim.rs`, built only with the `ursim` feature).

| WI | State | Notes |
|---|---|---|
| WI-21 URDF refresh | open | The `ur5` model already has UR5e geometry (`d1 = 0.1625`), which matches URSim. No import from UR's description repo yet. |
| WI-22 multi-model | done | `src/ur/` plus the variants `Ur5Variant`, `Ur5RobotiqVariant`, `Ur3eVariant`. A trait `UrVariant` stands in for `UrModel`. |
| WI-23 register contract v2 | done | The `registers.rs` table, generated script constants and budget/overlap tests. Implemented as in the B3 table: block 4 = limits, block 5 = test injection. The text of WI-29/31/32 still says block 5/7. |
| WI-24 RTDE | partial | Protocol v2, 500 Hz recipes, missing or in-use fields rejected. No thread: a 4 MB socket receive buffer queues the packets, decoded in order by `read_states`; timestamp gaps are counted (`diag_link`). There is no `rtde_set_watchdog`; the script watchdog covers a lost link. |
| WI-25 Dashboard | done | Includes `power on` / `brake release` with a wait for `RUNNING`, and a remote-control check before powering up. |
| WI-26 script loader | done | `no_op`, then `main` or `main_gripper`, assembled into one `def` with the constants header. The contract version is checked from the echo. |
| WI-27 script port | done | Integer µs timestamp and watchdog, servo with feedforward, config dispatch. A motion thread issues `speedj` every cycle and the loop counts missed cycles (output int 30, `diag_link[2]`); see deviation 5. |
| WI-28 lifecycle | done | See deviation 1. |
| WI-29 `write_command` | done | All declared modes, including 50. See deviation 2. |
| WI-30 `read_states` | done | One record per RTDE packet (C5). `cmd_timestamp_echo` is the kernel's `cmd_timestamp`, rebuilt from a 512-entry ring. The C2 fields are filled; `receive_time` is the socket read time (C13). |
| WI-31 contact and reflexes | done | Stop / yield / safety codes and the acknowledgement, verified on URSim with block 5 injection. |
| WI-32 config plane | done | Blocks 1, 2, 4 and 5, tare and setters. Per-robot calibration comes from a saved model file instead of reading `calibration.conf` (deviation 1). |
| WI-33 gripper | implemented, untested | URSim has no Robotiq; only the program compiles and runs. Needs hardware. |
| WI-34 Cartesian / admittance | done (URSim) | 31 and 21 are verified. Wrench (40): v = F/D, and an opposite `F_virt` cancels the wrench. Admittance (50) is declared (`cartesian_admittance: true`) and verified on URSim: hold, 10 N at K 1000 → 1.00 cm, F_virt cancel, K 1000 → 500 mid-stream without a jump, task-frame change, line trace, release; 0 overruns. The `target_wrench` sign was fixed to dexhal's `F_virt` (the bias is `-F_virt`); dexzero's `test_hw_ursim.py` checks it. Hardware and dexzero latency-injection tests are still open; see deviation 6. The block-6 wrench deadband (cmds 40 and 50; `F_virt` not deadbanded) and the ramped, additive cmd-40 feedforward are verified on URSim. |
| WI-35 waypoints | done (URSim) | Selected when `control_freq_hz` < `ur.controller_freq_hz` (`WAYPOINT_PERIOD` = 1 / `control_freq_hz`). Verified at 100 Hz: joint ramp smooth to within URSim's clock slips, Cartesian pose + rotation, admittance in waypoint mode with a stiffness change; 0 overruns. See deviation 7. |
| WI-36 manifests | done | Includes `ur:` as the last section, plus the aux labels. `latency` values are not measured yet. |
| WI-37 plugins | done | The variants are exported with `export_plugin!`; `forbid(unsafe_code)` is kept in the core crate. |
| WI-39 clock sync | partial | The host clock, `receive_time` and contract 0.5 adoption (renames, forwarded and echoed `cmd_timestamp`) are done (C13). The estimator is in the kernel (dexhal item 63). Controller-clock waypoint scheduling is done (register contract v3, `hw_timestamp` in ms in int 34; `ur.waypoint_drift_gain` removed). Remaining: dense-mode extrapolation of a late command by its age. |
| WI-40 contract 0.4 / ABI v5 | done | See the WI. URSim asserts `receive_time` (was `host_timestamp`) within a `perf_counter` bracket, a 0–50 ms echo round trip (about 6 ms measured), `wrench_valid` 1 → 0 after a payload change → 1 after tare, and `override_code` 3 and 4. |
| WI-41 dexzero adoption | open | `twin.py`'s layout (contract 0.5, 64 slots), the kernel clock mapping (dexhal item 63) and the dexhal drift fixes are done. |
| WI-38 tests | partial | Offline tests are done. URSim covers script compilation (every program, errors mapped to module and line), power-on at connect (the local-control refusal on default URSim; the power-on path needs Remote Control enabled), connect/reconnect, recovery from controller IK failures (guarded: override 4, no fault; an `inv_kin_convergence` exception that ends the program: link fault, then `clear_faults` restarts the script), all declared modes (including admittance and waypoint mode), watchdog, reflex codes and acknowledgement, safety latch, yield, config ack and standstill refusal, tare refusal, and runtime limits. The hardware suite (`cargo ur-hardware`) passes on URSim. Not covered: protective stop → `clear_faults`, latency vs. manifest, the 10-minute drop test, and the remaining hardware items. |

Deviations from the WIs:

1. **Connect does not send blocks 2 and 4, and does not push a payload or TCP.** The script starts with the manifest defaults as constants. A payload or TCP set before `connect` (e.g. from a saved model file) is checked against the controller's instead: a difference over 1 g / 0.1 mm / 1 mrad refuses the connection, so a stale file never overrides the pendant. Only a gravity set before `connect` is sent (block 1). The parts not set are adopted from the controller into the shadow, with inertia as zero because RTDE does not report it.
   - **Model checks at connect.** The primary interface must report a robot type and subtype matching the plugin before the control script starts, regardless of calibration. The plugin's nominal flange must also be within 2 cm / 0.05 rad of the controller's (`actual_TCP_pose` less `tcp_offset`). With a calibration installed, its flange pose must match the controller's DH table (primary interface, KinematicsInfo; `ur::primary`) within 10 µm / 10 µrad at four probe configurations. `tools/fetch_ur_model.py` (stdlib Python) saves that DH table, the TCP, the payload and the serial number (Dashboard `get serial number`) as a model file (TOML, `dexhal_plugin::model_file`). The config key `model=<path>` names it: the plugin loads it into the driver (`create`) and into the planning model (`create_math(config)`, ABI v7), so the host never parses it. The file's `[identity] serial` makes `connect` check the serial first, before powering on: another serial refuses the connection; a controller that does not report one (before PolyScope 5.6) is warned about. Relative paths resolve against the host process's working directory.
2. **Config scheduling.**
   - Setters and vendor commands are synchronous: the call returns after the ack, and the motion continues meanwhile (D8).
   - Only block 3 (admittance) is queued from `write_command`. It is resent every cycle until acknowledged, with no 1-in-2 cap, and dropped after 1 s.
   - Idle preempts it.
3. **I/O.** The analog outputs are taken as volts / 10 in the `standard_analog_output` ratio, current/voltage type fixed to voltage.
4. **Script fixes found on URSim.** `get_tcp_force()` returns a pose, and a URScript variable cannot change type. The wrench is copied into a list through a temporary (`tcp_force`).
   - A list variable cannot change length either, and an int literal must fit in int32 (the µs wrap constant is written as a float). Compile errors are rejected silently, and the previous program keeps running.
   - `min`/`max` are `urcommon.script` loops over a list, not builtins; `sqrt` is scalar-only.
5. **Motion thread and cycle budget.** URScript's per-cycle budget is small and dominated by interpreted statements; builtins (IK, pose and element-wise list arithmetic) are cheap. When a loop iteration spills into a second cycle, a `speedj(t = 2 ms)` issued by the loop expires and the arm decelerates.
   - The loop therefore only publishes `[a, qd]`; `ur_motion_thread` replays it with `speedj` every cycle and counts cycles. The loop takes `dt` = elapsed cycles × 2 ms (watchdog, contact and latch timers, waypoint clock, M-D-K) and adds the missed cycles to output int 30.
   - Hot paths use list arithmetic: the M-D-K step, Hermite evaluation, `scale_to_limits` and `joints_sub` (fast paths checked with the builtin `norm`, falling back to the exact per-joint loops), and the servo correction in its linear region.
   - The `TIME_SLICE` override in `urcommon.script` was removed; `TIME_SLICE` comes from `ur.controller_freq_hz`.
   - Measured on URSim: 0 overruns in dense, waypoint and admittance modes.
6. **Admittance details.**
   - Integrator: implicit (backward) Euler of m a + d v + k x = e per axis, `v' = (m v + (e − k x) dt) / (m + d dt + k dt²)`, unconditionally stable. m = 0 gives a first-order damper; m = d = 0 makes the axis rigid (x = v = 0).
   - Changing block 3's `task_frame` re-expresses the deflection and its rate in the new frame, so the commanded pose doesn't jump.
   - The wrench bias is subtracted in base axes before the rotation into `task_frame`.
   - `cartesian_admittance: true` is declared before the hardware overrun check WI-34 asks for; revert it if hardware shows overruns.
7. **Waypoint scheduling.** Segment ends used to accumulate `cmd_timestamp` gaps (host write times), so a host/controller clock-rate mismatch grew the lead, and with a state-paced kernel the network jitter in the write times showed up as velocity steps (2.8–4.7 % of cycles above 4e-3 rad/s per cycle on URSim). Since WI-39, segment ends accumulate `hw_timestamp` gaps on the controller clock, and the drift correction (`ur.waypoint_drift_gain`) and end-velocity scaling are gone. On URSim, the joint ramp shows 0 % of cycles above 4e-3 (max 1.3e-3) and the 100 Hz lag holds at 12 ms.
8. **No `speedl`.** At a singular or out-of-reach pose (URSim boots at `[0, −π/2, 0, −π/2, 0, 0]`, elbow and wrist singular), `speedl` raises `inv_kin_convergence`, a runtime exception that ends the program; the driver loses control and PolyScope shows a popup.
   - Every Cartesian velocity (cmd 21, cmd 40, the YIELD reflex) and every Cartesian servo step (cmd 31, cmd 50) goes through `ik_move`: goal = actual TCP pose advanced by one cycle for a servo step, or by `SPEEDL_HORIZON` (50 ms) for a velocity (base-axis rotation about the TCP, as `speedl`), joints from `get_inverse_kin(goal, qnear = q)`, velocity = joint step ÷ that time, scaled to the joint limits, published as `speedj`. Cartesian acceleration limits are replaced by the joint acceleration limit, except that cmd 21 first ramps its twist at the Cartesian accelerations (`cartesian_acceleration`, block 4), as `speedl`'s `a`/`aRot`, from the actual TCP speed on entry; without the ramp every step of the host's twist reached the arm at the joint acceleration limit and the arm vibrated, most while accelerating and decelerating.
   - `get_inverse_kin_has_solution` is not sufficient: at the singular pose it reports a solution for an unreachable step, and `get_inverse_kin` returns q unchanged. `ik_move` therefore checks the solution with `get_forward_kin` (5 µm, 1e-5 rad), and refuses a solution whose joint step exceeds 20× the joint speed limit (another IK branch).
   - `get_inverse_kin` has a dead band: for a step up to about 1 µm (1e-6 rad) it returns the seed unchanged. A 1 µm guard therefore flagged ordinary small steps as unreachable (sporadic override 4 at mode switches and path corners), so the guard is 5 µm. A sub-5 µm step that the IK misses simply doesn't move the arm. With one-cycle velocity steps, a twist slower than about 0.5 mm/s (1 µm per 2 ms cycle) produced no motion, and one near that speed alternated between no step and the full step every cycle, which made the arm vibrate under slow SpaceMouse teleop. Velocities therefore look ahead `SPEEDL_HORIZON` (dead band about 0.02 mm/s); the servo steps stay one cycle, since their correction is bounded by the error in one cycle.
   - A refused step stops the arm for that cycle and reports override type 4 (unreachable). It is not latched: a reachable target resumes motion. Verified on URSim (`ursim_cartesian_ik`), with 0 overruns in all tests.
9. **Host–controller clock sync is only partly ported.** dexware's `connection.py` estimated `_hw_clock_offset` (host receive time − controller `timestamp`, re-estimated from every sample whose echo arrived within 4 ms of the command) and reported host-clock state timestamps. Here every packet carries both clocks: `CoreState.hw_timestamp` is the raw controller time and `receive_time` is the host receive time on the shared `perf_counter` timebase (C13). Receive time includes the network and reader-thread latency (a fraction of a ms on a LAN); the kernel's filtered estimator (dexhal item 63) removes it and writes the mapped `timestamp`.

## dexhal contract (`dexhal/`)

**WI-1: Command timestamp and echo** (C1, phase 1).
- Add `CoreCommand.cmd_timestamp` and `CoreState.cmd_timestamp_echo`, with the NaN rules.
- Update the wire layout, views and mock, and bump the version.

**WI-2: Reflex semantics** (C3, phase 2).
- Document NaN as disabled.
- Add `reflex_frame[7]`, or define reuse of `task_frame`.
- Define the `native_reflex_fired` codes and the latch, acknowledge and re-arm rules.

**WI-3: State delivery** (C5, phase 2). Superseded by dexhal item 64 (thin drivers, contract 0.5): `read_states` batch reads replace the catch-up ring, and manifest `latency.timing` (`state_paced` / `kernel_clock`) replaces the `latency.state_paced` flag. UR adoption done: the RTDE reader thread is gone, `read_states` drains the socket, the connect-time handshakes read the socket directly, and the manifests declare `timing: state_paced`.

**WI-4: Standard fault codes** (C7, phase 1). Adopt the dexzero `driver_fault` set; each driver documents its native-to-standard mapping.

**WI-5: Native tare and filter constant** (C4, phase 2).
- Add `tare_wrench_native()` with the `Applied` pattern.
- Add manifest `compliance.native_filter_tau`.

**WI-6: `CoreState.speed_scaling`** (C2, phase 1).

**WI-7: Diagnostics block** (C9, phase 1). Define the standard `diag.*` aux names.

**WI-8: Gripper semantics** (C10, phase 2): SI units, NaN means hold, measured versus target force, open and close endpoints.

**WI-9: Lifecycle wording** (C8, phase 1): `connect` is idempotent, `disconnect` leaves a safe hold, and the manifest adds `lifecycle.disconnect_power_off`.

**WI-10: Multi-model plugins** (C12, phase 1). Decide between one cdylib per variant and `create_math(config)`.

**WI-40: Contract 0.4 and host clock** (C2, C13; done).
- `CoreState` gains `host_timestamp`, `cmd_timestamp_echo`, `gripper_cmd_timestamp_echo`, `speed_scaling`, `override_code` and `wrench_valid` after `native_reflex_fired` (`CoreState::LEN` 56 → 62), plus the `override_code` constants. `CONTRACT_VERSION` 0.4.0; manifests declare `version: "0.4"`.
- `HostClock` in dexhal; `dexhal_plugin::perf_counter`; plugin `ABI_VERSION` 5 with the `clock` argument on `driver_create` and `PluginDriver::create(config, clock)`.
- Mock driver stamps `host_timestamp`; sim bindings expose the new fields in `state_layout()`.

## dexzero

**WI-11: Use the command echo** (phase 1).
- Measure the round trip from `cmd_timestamp_echo` when it is finite.
- Report measured against manifest latency.

**WI-12: Ingest catch-up samples** (phase 2). Merge the WI-3 ring into the k-deep history in timestamp order, and count overflows as overruns.

**WI-13: Optional state-paced ticking** (phase 4).
- When a driver declares `timing: state_paced`, the arm's executor ticks on the return of `read_states`, and a run of timeouts counts as comm lost (dexhal item 64).
- §6 multi-arm arbitration aligns ticks by `state.timestamp` (D6).

**WI-14: Reflex threshold fix** (phase 2).
- Stop rotating and `abs`-ing threshold boxes (dexzero `kernel/src/executor.rs`); this also stops NaN axes turning into 0.
- Send thresholds in the command frame with `reflex_frame`.

**WI-15: Reflex reporting** (phase 2).
- Raise `CONTRACT_BROKEN` only for code 1 without a valid wrench, never for code 2.
- Rely on the abort for the acknowledgement.

**WI-16: Single tare authority** (phase 2).
- Use `tare_wrench_native()` when tare is applied natively.
- Require native payload when native reflexes are on.
- Use `native_filter_tau` in the `Conditioner` when native reflexes are active.

**WI-17: Speed scaling and session limits** (phase 2).
- Time-scale the reference or fault when `speed_scaling < 1`.
- Add sticky session-level limit tightening.

**WI-18: Waypoint streaming** (phase 4).
- A per-arm option to stream time-stamped waypoints at the manifest `control_freq_hz` instead of the 500 Hz dense reference.
- `cmd_timestamp` is the time the reference applies (D1).

**WI-19: Docs** (phase 2). Fix the dexzero `docs/specs/compliance.md` §8 line that says no field reports a native reflex. Document:
- the reflex frame
- the acknowledgement
- NaN as disabled
- catch-up ingestion

**WI-41: Adopt contract 0.4** (phase 1).
- IPC state layout (`ipc/src/lib.rs` `state`), `client.py` field map, recorder and docs (`ipc.md`, `api.md`, `compliance.md`) carry the C2 fields as first-class fields, not aux.
- The recording carries the mapped `timestamp` (contract 0.5) as the frame time, with `hw_timestamp` and `receive_time` alongside, so arm states align with camera frames. dexzero's MCAP recorder (`mcap.py`) that this item named is gone: the kernel's `state` channel now carries a schema that names `timestamp` as its time field, and recorders read the channel directly.
- The executor uses `override_code` and `wrench_valid` (do not run force reflexes on an invalid wrench) and `speed_scaling` (WI-17).
- ~~Fix the pre-existing dexhal drift that keeps the kernel from building~~ (done with dexhal item 63): `inverse_kinematics` → `ik_one(…, IkKind::Near)`, `DynamicsSource::Learned`, and the UR manifest's vendor section stripped in `routes_and_7dof.rs`.

**WI-20: UR arm configuration** (phase 1). Add `[[arm]]` params (IP, model, end effector) following WI-10, and an integration test against URSim.

## dexforge-ur (`repos/dexforge-ur`)

**WI-21: Refresh the URDF and regenerate** (C11, phase 1).
- **Import from UR:** take `default_kinematics.yaml`, `physical_parameters.yaml`, `joint_limits.yaml` and `ur.urdf.xacro` from UR's official ROS2 description repo, and generate a URDF per model with xacro.
- **Regenerate per model** with `codegen/scaffold.py` and `ssik build <urdf>`: `generated_dynamics.rs`, `ik_solver.rs`, and the test data.
- **Keep the DH-vs-FK test** (`controller_dh_is_the_plugin_flange`) as the guard that UR's DH frames are the driver's.
- **Re-run** the DH-vs-FK, dynamics parity, IK and performance tests.
- **Models:** UR5e first, then UR3e, UR10e, UR16e, UR20 and UR30 as needed. Decide whether CB3 UR5 is kept or dropped.

**WI-22: Multi-model restructure** (A2, phase 1).
- Create `src/ur/` and the generic `UrDriver<M: UrModel>`.
- Strip `drivers/<model>/` down to model data.
- Add per-variant manifests and plugins, and per-model re-exports in `lib.rs`.

**WI-23: Register contract v2** (B3, D8, phase 1, extended in phases 2–3).
- A versioned table in `src/ur/registers`, upper range 24–47 only: the fixed, motion and config layouts, and the config-block table.
- Script constants generated from the same table, including block ids and payload offsets.
- A test that no layout exceeds 24 doubles or 24 ints, and that the fixed registers never overlap the multiplexed ones.

**WI-24: RTDE client** (phase 1).
- **Protocol:** handshake and version check.
- **Recipes:** 500 Hz output (125 Hz on CB3) and the input recipe; fail on missing fields; per-version recipes.
- **Reading:** a non-allocating receive path; the catch-up ring (WI-3), filled in phase 2; a blocking read with a deadline (phase 4).
- **Watchdog:** `rtde_set_watchdog` where available.

**WI-25: Dashboard client** (C8, phase 1).
- **Commands:** remote-control check, `robotmode`, `safetystatus`, `power on`, `brake release`, `unlock protective stop`, `close safety popup`, `stop`, `power off`.
- **Behavior:** every call has a timeout and returns a typed error.

**WI-26: Script loader** (phase 1).
- Load `no_op`, then the assembled `main.script` per variant.
- Inject the static constants only: `TIME_SLICE`, default clamps, default watchdog limit, `STANDSTILL_EPS`, `TEST_INJECTION`, waypoint mode, contract version, gripper `open`/`closed` counts (from the manifest, [r7]).
- Verify the contract version from the echo.

**WI-27: `urcontrol.script` phase 1 port** (B4).
- Watchdog on `cmd_timestamp`.
- Joint servo with feedforward (D5).
- `speedj`/`speedl`/stop as they are.
- The echo and override diagnostics, and cycle-overrun counting.
- Integer µs timestamp and echo, applied wrap-safe (C1); the fixed reflex-action, watchdog-limit and command-flag ints applied on every cycle.
- Config command dispatch (90), with blocks 1, 2 and 5: standstill and mode gating, ack and result, `tare_pending`, and continued motion during a config cycle (D8).
- Remove the startup tare and the payload-inertia hack.

**WI-28: Lifecycle** (C8, phase 1).
- **`connect`:**
  - Remote-control check; power on and brake release only if needed, then wait for `RUNNING`; refuse if the safety mode isn't normal.
  - RTDE setup and script load.
  - Send the initial config blocks and wait for each ack: block 1 (payload, TCP, gravity), block 2 (force detection and reflex frame), and block 5 (limits). No tare at connect (C4). Keep the reflex action at −1; arm the watchdogs.
  - Wait for the first echo. Every step has a timeout.
- **`disconnect`:** Idle, wait for standstill, stop the script, close RTDE; power off only per the manifest.
- **`clear_faults`:** unlock the protective stop, close the popup, reload the script if it stopped, re-arm, and wait for the echo.
- No gripper motion and no automatic reconnect.

**WI-29: `write_command`** (phase 1, with modes extended in phase 3).
- **Mode dispatch:**

  | ActiveMode | Script command | Phase |
  |---|---|---|
  | Idle | 0 | 1 |
  | `JointPos` | 30 | 1 |
  | `JointVel` | 20 | 1 |
  | `CartesianPose` | 31 | 3 |
  | `CartesianTwist` | 21 | 3 |
  | `CartesianWrench` | 40 | 3 |
  | `CartesianAdmittance` | 50 | 3, after WI-34 passes |
  | anything else | `NotSupported` | |

- **Every write (motion or config) sends the fixed ints:** the µs `cmd_timestamp`, `cmd_type`, the reflex action, the watchdog limit, the gripper ints and the command flags. A motion write also sends the target, feedforward, wrench bias and reflex thresholds. The I/O goes in the RTDE standard fields.
- **Config scheduling** (D8):
  - Keep a shadow of the slow fields (reflex frame → block 2; admittance M/D/K and `task_frame` → block 4) and queue a config block when one changes. The thresholds aren't shadowed; they go on every motion write. [r7]
  - Send dependent blocks before the command's first motion packet.
  - Cap config to one cycle in every two during motion; Idle preempts.
  - Drain the queue of setter and vendor-command blocks.
- **Constraints:** non-allocating, including the queue (fixed capacity); one RTDE input packet per call.

**WI-30: `read_states`** (phase 1).
- **Motion and force:**
  - `q`/`qd` from `actual_q`/`actual_qd`.
  - `tcp_pose` as a quaternion; `tcp_twist`.
  - `wrench` is the raw `actual_TCP_force` (base frame, gravity-compensated).
  - `torque` is NaN unless current-to-torque constants are declared.
- **Gripper and I/O:** gripper width and object; the I/O fields.
- **Contract fields:**
  - `in_contact` and `native_reflex_fired`
  - `hw_timestamp` (RTDE), `receive_time`, `cmd_timestamp_echo`, `speed_scaling`
  - `robot_mode`, `fault_code` (C7)
- **Diagnostics:** the `diag.*` block.

**WI-31: Native contact and reflexes** (C3, C4, phase 2).
- The script's force pipeline, the reflex frame and the latch codes. Thresholds come from double 42–47 on every motion command, the frame from block 2, and the action from fixed int 26 on every cycle. [r7]
- The safety limit as code 2 with no auto-resume.
- Test-only wrench injection (block 7).
- Declare `native.contact_detection`, `native.reflexes` and `compliance.native_filter_tau`.

**WI-32: Configuration plane** (D8, phase 2).
- **Native setters:**
  - Payload, TCP and gravity share block 1. The driver merges each setter with the shadow copy of the other two, and refuses with an error when the arm isn't at standstill.
  - Tare is command flag bit 0 (B3), with the same standstill gate. [r7]
  - Results are reported in `diag.config_ack_seq`, and a nack raises `fault_code` 5.
- **Limits:** session-level limits map to block 5.
- **TCP sync:** keep PolyScope's TCP equal to the kernel TCP.
- **Vendor commands:** Dashboard passthrough, gripper calibrate (command flag bit 1), contract version, force-detection parameters (block 2), test injection (block 7). These wait for the ack and return a nack as an error. Per-robot calibration is not a vendor command: it comes from a saved model file.

**WI-33: Gripper** (C10, B4, phase 2).
- **Script:** the `rqcontrol.script` changes from B4: renumbered registers, int timestamp echo, calibration on request. Validate on hardware.
- **Driver:**
  - SI-to-count conversion with calibrated endpoints; NaN hold; reject while uncalibrated.
  - The counts come from the manifest. Nothing is persisted or restored at runtime. [r7]
  - A presence check at connect.

**WI-34: Cartesian servo and native M-D-K admittance** (D2, D3, D4, phase 3).
- **Cartesian servo (31):** with the D3 fixes.
- **Wrench (40):** K = 0 admittance with a wrench bias (`-target_wrench`). The feedforward twist (`target_twist`) is added to the admittance velocity, ramped at the Cartesian accelerations like cmd 21 (state shared with cmd 21, seeded from the actual TCP speed on entry), so a hand on the arm adds to a commanded motion (kinesthetic guidance during teleop).
- **Admittance (50):** the M-D-K integrator in `task_frame`. Gains and frame come together in block 4, applied in one cycle with no jump. Speed path only.
- Declare `native.cartesian_admittance: true` only after it passes dexzero's latency-injection and stability tests, and the hardware shows no cycle overruns.

**WI-35: Waypoint interpolation mode** (D1, phase 4). Script-side Hermite interpolation of time-stamped waypoints with a one-waypoint buffer. The manifest variant declares its `control_freq_hz`.

**WI-36: Manifests per variant** (phase 1, updated per phase).

| Section | Settings |
|---|---|
| `control_modes` | as WI-29 per phase; `realtime: true`; `native.realtime_mode_switch: true` |
| `native` | `cartesian_admittance` false until WI-34; `contact_detection`/`reflexes` from phase 2; `payload`/`tcp_offset`/`gravity` true once WI-32 lands |
| `sensing` | `wrench: true`, `wrench_frame: base`, `wrench_is_gravity_compensated: true`; `torque` per WI-30; `gripper` per variant |
| inertials | `has_static_inertials: false`, `has_residual_inertials: true` |
| `latency` | measured `staleness`/`dispatch`; `hardware_watchdog_ms: 500`; `state_paced` from phase 4 |
| `compliance` | `max_wrench`, `native_filter_tau` |
| `gripper` | `max_width`, `max_force`, conversion constants per gripper model, `open` and `closed` counts [r7] |
| `limits` | joint and `cartesian_*` |
| `lifecycle` | `disconnect_power_off: false` |
| `aux` | `diag.*`, catch-up ring |

**WI-37: Plugin export** (C12, phase 1).
- `crate-type = ["rlib", "cdylib"]` and a `dexhal-plugin` dependency.
- A `plugin.rs` per variant, modelled on [the mock's](../../dexhal/mock/rust/src/plugin.rs).
- `create(config)` parses IP and the startup payload/TCP. The gripper counts come from the manifest. [r7]
- Keep `forbid(unsafe_code)`.

**WI-39: Host–controller clock sync** (phase 2). The host clock and the per-packet receive time are done under WI-40. The estimator, the mapped `timestamp` and their tests moved to dexhal item 63 (contract 0.5): the kernel maps `hw_timestamp` onto the host clock with the shared `dexhal::math::clock_sync`, so the driver no longer estimates or reports the mapping. What remains here:
- ~~**Adopt contract 0.5.**~~ Done: `timestamp` → `hw_timestamp`, `host_timestamp` → `receive_time`, `timestamp` left `NAN`, and the kernel's `CoreCommand::cmd_timestamp` forwarded on the wire and echoed (URSim checks the echo). Forwarding `CoreCommand::hw_timestamp` is part of the next bullet.
- **Waypoint scheduling on the controller clock.** Waypoint rates are fixed and divide the controller rate (dexhal item 64), and each command carries the `hw_timestamp` of its basis state (dexhal item 63). Send it in ms (UR's resolution; every controller period is a whole number of ms) in one int register; each segment ends one waypoint period after its `hw_timestamp`, so no clock mapping is needed in the driver. This removes the host-clock `cmd_timestamp` gap scheduling and `ur.waypoint_drift_gain`. The watchdog still compares wire `cmd_timestamp` values, so it is unaffected. Dense mode uses the same `hw_timestamp` to extrapolate a late command by its age.
- **Test.** On URSim (which runs ~4 % slow), the waypoint lead stays at one period with no drift correction. **Done** (`ursim_waypoints`: 0 % rough cycles; `hw_waypoints_100hz` on URSim: 12 ms lag). The dense-mode extrapolation is still open.

**WI-38: Tests** (every phase).
- **Offline:**
  - the register table matches the generated script constants, and the register budget isn't exceeded
  - unit conversions
  - the quaternion ↔ rotation-vector round trip
  - the catch-up ring ordering
  - config scheduling: shadow diffing including NaN, dependent-block ordering, the rate cap, Idle preemption
  - µs timestamp wrap: the encoding, ring reconstruction of the echo across the 2³¹ wrap, and the script's wrap-safe difference
- **Against URSim e-series:**
  - connect, disconnect and reconnect with no gripper motion
  - each mode tracks its stream with lag at most the declared latency
  - a lost link stops the arm through the watchdog
  - a Cartesian velocity at the singular boot pose holds the arm with override type 4 and no runtime exception; a twist rotates about the TCP in base axes
  - reflex codes, acknowledgement and re-arm, using wrench injection
  - each config block: ack, the nack codes (including standstill rejection), `tare_pending` after block 1, motion continuity across config cycles (no visible step in `actual_q`)
  - command flags: tare and calibration request and echo, refusal when not at standstill, and no re-trigger while the bit stays set [r7]
  - reflex thresholds on motion commands take effect in the same cycle, and hold their values through config cycles [r7]
  - the reflex action and its acknowledgement work during config cycles
  - protective stop → `fault_code` → `clear_faults`
  - the echo-measured latency matches the manifest
  - no dropped samples over 10 minutes
- **On hardware:**
  - the hardware suite (`cargo ur-hardware`, `rust/tests/hardware/`, also passes on URSim): free-space squares, circles and rotations relative to the start pose, for every move type (joint position and velocity, Cartesian pose, twist and admittance, wrench hold, 100 Hz waypoints). A host-side preflight rejects limits and singularities before motion; each run is recorded and validated from proprioception (tracking error, closure, lag, clean fault and override codes)
  - gripper behavior unchanged after the `rqcontrol.script` changes: commands, object detection, timestamp echo, counts loaded from the manifest, calibration on request (command flag bit 1)
  - force thresholds and the timing of the native-versus-kernel trigger
  - admittance stability and the cycle-overrun budget
  - a held goal for more than 0.5 s, against the dexware watchdog behavior (B5.3)

## Renumbering from r3

| r3 | r4 |
|---|---|
| WI-1 … WI-10 | WI-1 … WI-10 (WI-3 is redefined as catch-up plus optional state pacing) |
| WI-11 | WI-11 |
| WI-12 (state-paced executor) | WI-12 (catch-up ingestion) + WI-13 (optional, phase 4) |
| WI-13 … WI-15 | WI-14 … WI-16 |
| WI-16 | WI-19 |
| WI-17 | WI-17 |
| WI-18 | WI-20 |
| — | WI-18 (waypoint streaming, new) |
| WI-19, WI-20 | WI-21, WI-22 |
| WI-21, WI-22, WI-23 | WI-24, WI-25, WI-23 |
| WI-24 (script port) | WI-26 (loader) + WI-27 (phase 1 port) + WI-31 / WI-34 / WI-35 |
| WI-25 | WI-33 |
| WI-26, WI-27, WI-28 | WI-28, WI-29, WI-30 |
| WI-29, WI-30, WI-31 | WI-31, WI-33, WI-32 |
| WI-32, WI-33, WI-34 | WI-36, WI-37, WI-38 |
| WI-35 (optional, phase 4) | WI-34 (core, phase 3) |
