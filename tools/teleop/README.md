# SpaceMouse teleop

Drive any dexhal arm plugin with a 3Dconnexion SpaceMouse. This is a minimal port
of dexware's `data/recorder.py` teleop (no keyboard or homing).

```
pip install pywinusb
python teleop.py <plugin.dll> --config "host=192.168.1.10"
```

- **Axes.** Each axis (about ±1 at full deflection) is cubed for fine control
  near centre, sign-mapped (`--signs`, default dexware's `-1,-1,1,-1,1,-1` for
  x, y, z, pitch, roll, yaw) and taken as m/s and rad/s, as in dexware. The
  twist is then speed-capped, acceleration-ramped and smoothed (see
  [Motion tuning](#motion-tuning)), and sent as a
  base-frame `CartesianTwist`. By default one command goes out per arm state
  sample (500 Hz on a UR e-Series); `--rate HZ` uses a fixed rate instead. A
  stepwise twist (SpaceMouse reports, a slower command rate) makes the arm
  vibrate, most at the start and end of a move.
- **Recording.** `--record SECS` writes a CSV (`--record-file`, default
  `teleop_<time>.csv`) of every state sample, from 0.5 s before the first
  deflected axis for SECS seconds. Each row holds the host time, the device
  axes and buttons, the goal and sent twist, the command's `cmd_timestamp`, and
  the full state (`CoreState` slot names, then the manifest's aux tail as
  `aux0`, `aux1`, ...).
- **Gripper.** Button 0 opens to `--open-width`, which the driver clamps to the
  gripper's range. Button 1 closes. Releasing a button holds the current width.
  Drivers without a gripper ignore these commands.
- **Exit.** Ctrl+C idles the arm, then disconnects.
- **Compliance.** `--mode wrench` makes the arm compliant while it is driven,
  so it can also be guided by hand (kinesthetic teaching), as in dexware. The
  twist goes out as the feedforward of a base-frame `CartesianWrench` with a
  zero target wrench, and the controller adds the velocity of its own
  admittance to it. At start the wrench is tared (keep the tool clear) and the
  deadband is set on the driver; a driver without these prints a warning. The
  UR driver supports it; other drivers may refuse `CartesianWrench`.

  | Option | Default | Meaning |
  |---|---|---|
  | `--damping` | 5, 0.2 | Admittance damping (N·s/m, N·m·s/rad): a 10 N push moves the tool at 2 m/s. This is dexware's admittance 1; raise it for a stiffer feel |
  | `--mass` | 1, 0.04 | Admittance mass (kg, kg·m²): the push reaches its speed with a time constant of mass / damping (0.2 s). Keep it well above the tool's mass: the flange sensor also reads the tool's inertia, so a light or zero mass closes a fast loop and the arm buzzes (about 34 Hz on a UR3e with a gripper). Raise it if the arm still buzzes |
  | `--deadband` | 3, 0.5 | Per-axis deadband on the external wrench (N, N·m), so sensor noise and small forces don't drift the arm |

  Each takes `force,torque` or six values (x, y, z, rx, ry, rz in base axes).
  Zero damping and zero mass make that axis stiff, e.g. `--damping 5,5,5,0,0,0
  --mass 1,1,1,0,0,0` lets the hand translate the tool but not rotate it.
- **Without a device.** `--demo SECS` replaces the SpaceMouse with a scripted
  slow circle in the horizontal plane plus one open/close. Use it to check a
  plugin end to end, e.g. against URSim:

  ```
  python teleop.py ..\..\..\repos\dexforge-ur\target\debug\dexforge_ur_ur5.dll --config "host=127.0.0.1" --demo 6
  ```

## Motion tuning

| Option | Default | Meaning |
|---|---|---|
| `--max-lin` | 0.5 m/s | Linear speed cap (norm of x, y, z), as in dexware |
| `--max-ang` | 1.0 rad/s | Angular speed cap (norm of the rotation axes), as in dexware |
| `--max-lin-acc` | 1.5 m/s² | Linear acceleration when speeding up |
| `--max-ang-acc` | 5.0 rad/s² | Angular acceleration when speeding up |
| `--max-lin-dec` | 4.0 m/s² | Linear deceleration when slowing, stopping or reversing |
| `--max-ang-dec` | 12.0 rad/s² | Angular deceleration when slowing, stopping or reversing |
| `--smooth` | 0.1 s | Moving-average window after the ramp; 0 disables |

The stages run in that order:

1. **Speed cap.** The goal twist is capped at `--max-lin` and `--max-ang`.
2. **Ramp.** The sent twist moves toward the goal at the acceleration limits.
   The higher deceleration limits make the arm stop promptly when the device
   is released.
3. **Smoothing.** The moving average turns the ramp's acceleration steps into
   ramps, so jerk is at most accel / window. It also nulls 1/window Hz, so the
   corners don't ring the arm's structural modes (about 6–12 Hz on a UR5e).
   The cost is about window / 2 of added delay.

With the defaults, releasing the device at 0.2 m/s stops the arm in about
130 ms and 15 mm.

The UR control script also ramps at the manifest's `cartesian_acceleration`
(5 m/s², 15 rad/s²). Host limits above that have no further effect.

Tuning examples:

```
# slower, gentler motion for fine work
python teleop.py <plugin.dll> --config "host=192.168.0.2" --max-lin 0.1 --max-ang 0.3

# snappier: faster speed-up and stop, shorter smoothing (more risk of ringing)
python teleop.py <plugin.dll> --config "host=192.168.0.2" --max-lin-acc 3 --max-lin-dec 5 --smooth 0.06

# arm still rings at the start or end of moves: smooth more, decelerate less
python teleop.py <plugin.dll> --config "host=192.168.0.2" --smooth 0.15 --max-lin-dec 2.5

# dexware's original behaviour: 0.6 m/s² and 2 rad/s² both ways, no smoothing
python teleop.py <plugin.dll> --config "host=192.168.0.2" --max-lin-acc 0.6 --max-lin-dec 0.6 --max-ang-acc 2 --max-ang-dec 2 --smooth 0
```

Add `--record 5` to any of these to capture a CSV of the result for comparison.

## Plugin loading

The plugin is loaded through the dexhal plugin C ABI (ABI 8, contract 0.5) with
`ctypes`. The driver is given the library's own exported `dexhal_perf_counter`
as its host clock, so its timestamps are on the `time.perf_counter()` timebase.
Reading the device uses `pywinusb`, so device input is Windows only; `--demo`
works anywhere.
