# dexforge-ur

dexhal driver for Universal Robots e-Series arms (dexzero, dexforge). The
design and the register contract are in [spec.md](spec.md).

Layout:
- `rust/` - the `dexforge-ur-core` crate (no_std models; `std` adds the driver)
  - `src/ur/` - **one driver implementation for every UR model**: `UrDriver`,
    register contract (`registers.rs`), RTDE and Dashboard clients, script
    assembly and upload, the `ur:` manifest section (`vendor.rs`), and the
    controller programs in `src/ur/script/` (`urcontrol.script`,
    `rqcontrol.script`, ...)
  - `src/drivers/<model>/` - model data only: generated kinematics, dynamics
    and IK, and the variants (`Ur5Variant`, `Ur5RobotiqVariant`,
    `Ur3eVariant`), each a kinematic model plus a manifest
  - `manifest*.yaml` - one manifest per variant: dexhal keys, then the `ur:`
    section (gripper, force-detection defaults, ...)
- `plugins/<variant>/` - `cdylib` dexhal plugins (`dexforge_ur_ur5`,
  `dexforge_ur_ur5_robotiq`, `dexforge_ur_ur3e`), each exporting the shared
  driver for one variant

Adding a model: generate `src/drivers/<model>/` with the codegen, add a
variant (`impl UrVariant for ...`) with its manifest and primary-interface
robot type/subtype, and a plugin crate. No driver code is model-specific.

Plugin config blob: `host=192.168.1.10;power_on=true;timeout_ms=2000`
(`test_injection=true` enables wrench injection, simulation only;
`control_freq_hz=100` overrides the manifest's kernel rate).
Connecting requires the primary interface (port 30001) to report a robot
type and subtype matching the plugin, even without a saved calibration.

Control modes (spec D1, D2):
- **Dense mode** (`control_freq_hz` = `ur.controller_freq_hz`, 500 Hz): the
  script servos to each command with velocity feedforward.
- **Waypoint mode** (`control_freq_hz` below `ur.controller_freq_hz`): the
  script interpolates the time-stamped targets with cubic Hermite segments
  (one-waypoint buffer; segment durations from the commands' `hw_timestamp`
  differences on the controller clock, so no drift correction is needed).
- **Native admittance** (`CartesianAdmittance`, `cartesian_admittance: true`):
  an implicit-Euler M-D-K integrator in `task_frame` on the controller,
  speed-control path only (never `force_mode()`); gains and frame arrive as
  config block 3 when they change. Works in both modes.

The script's control loop runs beside a motion thread that issues `speedj`
every controller cycle, so a loop iteration that overruns holds the last
velocity for a cycle instead of decelerating; missed cycles are counted in
`diag_link[2]`. Cartesian velocities are converted to joint velocities through
the controller IK instead of `speedl`, so an unreachable or singular target
holds the arm and reports `CoreState.override_code` 4 (unreachable) instead of
ending the program.

State carries both clocks on every sample: `hw_timestamp` is the controller
time, `receive_time` the host receive time on the `perf_counter` timebase (the
plugin host's `HostClock`); the kernel maps the controller time onto the host
clock in `timestamp` (contract 0.5). The kernel's `cmd_timestamp` is forwarded
to the script and echoed in `cmd_timestamp_echo`; `speed_scaling`,
`override_code` and `wrench_valid` (0 after a payload/TCP change until the next
tare) are `CoreState` fields too. Aux carries diagnostics only (`diag_*`,
`joint_temp`, `joint_current`).

The driver runs no threads (dexhal thin-driver model): the RTDE socket's
receive buffer (4 MB requested) queues the 500 Hz output packets, and
`read_states` decodes them in order on the caller's thread, one state record
per packet, blocking only up to the caller's deadline. The manifests declare
`latency.timing: state_paced`, so dexzero ticks on each sample. Gaps in the
controller timestamp (packets the controller never delivered) are counted in
`diag_link[1]`.

Build and test:

```powershell
cargo build --workspace                       # library + plugin DLLs
cargo test --workspace                        # offline tests, plugin loading
cargo ursim                                   # tests that need a controller (URSim, below)
cargo run -p dexforge-ur-core --example ur_script > program.script   # assembled controller program
```

The tests that need a controller are a separate test target, `ursim`
(`rust/tests/ursim/`, `plugins/ur5/tests/ursim.rs`), built only with the
`ursim` feature, so `cargo test` never compiles them. `cargo ursim` (an alias
in `.cargo/config.toml`) enables the feature and runs them, one at a time.
`UR_SIM` selects the simulator; the default is 127.0.0.1 (URSim in local
Docker / WSL). These tests never run on a real arm: the hardware suite uses
its own variable, `UR_REAL`, and the URSim tests refuse to start when
`UR_SIM` equals `UR_REAL`. Filter as usual: `cargo ursim -- script::`.

- `script::` uploads every assembled program with `halt` first (compiled, not
  executed) and reports each controller error as module, line and reason, e.g.
  `urcontrol.script:771 (program line 986, col 7): compile_error_name_not_found:…`.
- `lifecycle::` checks that `connect` powers on and releases the brakes, and
  that `disconnect` keeps power. URSim starts in local control, where the
  driver refuses network power-on (as e-series hardware does), and the test
  verifies only that refusal; enable Remote Control in PolyScope (Settings >
  System > Remote Control) to cover the power-on path.
- `driver::` moves the arm a few centimetres around its current pose and uses
  wrench injection in place of contact. URScript runtime errors show up as a
  popup in PolyScope; dismiss it before the next upload.
- The plugin crate's `ursim` connects through each plugin DLL (build them
  first).

### Hardware suite

`rust/tests/hardware/` is a short acceptance run for a real arm (it also passes
on URSim). It reads the arm's current pose and runs free-space motions relative
to it, for every move type:
- joint position and joint velocity (sine wave, joint circle);
- Cartesian pose (square, horizontal and vertical circle, rotation about z);
- Cartesian twist and admittance (square, circle);
- wrench hold;
- 100 Hz waypoints.

Each motion is recorded from proprioception and checked for tracking error,
closure, lag and a clean `fault_code` / `override_code`. Before moving, a host-side
preflight walks every path through IK and rejects joint limits (0.3 rad
margin), shoulder/elbow/wrist singularities and steps over the table limit.
Assumes a table-mounted arm with about 10 cm free around the TCP.

```powershell
$env:UR_REAL = "192.168.1.10"      # required (cargo ursim uses UR_SIM)
$env:UR_MODEL = "ur3e"             # ur5, ur3e or ur5_robotiq; detected from the controller if unset
$env:UR_HW_MIN_Z = "0.10"          # lowest TCP z in base frame (m)
cargo ur-hardware --release -- --nocapture --test-threads 1
```

Before running:
- Put the arm in Remote Control with the speed slider at 100 %.
- Start from a bent-elbow pose away from limits.

Recordings go to `target/tmp/ur_hardware/<test>.csv`. On URSim the full run
takes about 100 s. Typical results there:

| Motion | Max error | Lag |
|---|---|---|
| Cartesian pose | 0.16 mm | about 58 ms |
| Cartesian twist | 2 mm | |
| Admittance | 0.15 mm | |
| Joint position | 5e-4 rad | about 8 ms |
| 100 Hz waypoints | | 16–18 ms |

To run with URSim:

docker pull universalrobots/ursim_e-series

docker run -d --name ursim `
  -e ROBOT_MODEL=UR5 `
  -p 5900:5900 `
  -p 6080:6080 `
  -p 29999:29999 `
  -p 30001:30001 `
  -p 30002:30002 `
  -p 30003:30003 `
  -p 30004:30004 `
  universalrobots/ursim_e-series


  URSim boots with the simulated arm powered off. Either click the power button in PolyScope (http://localhost:6080/vnc.html) or send power on\n followed by brake release\n to 127.0.0.1:29999 over TCP before starting your RTDE connection.

Host IP: Both native Windows processes and WSL2 processes connect to 127.0.0.1.