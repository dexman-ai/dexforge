# SpaceMouse teleop

Drive any dexhal arm plugin with a 3Dconnexion SpaceMouse. This is a minimal port
of dexware's `data/recorder.py` teleop (no keyboard, homing or recording).

```
pip install pywinusb
python teleop.py <plugin.dll> --config "host=192.168.1.10"
```

- **Axes.** Each axis is cubed for fine control near centre, sign-mapped
  (`--signs`, default dexware's `-1,-1,1,-1,1,-1` for x, y, z, pitch, roll, yaw),
  scaled by `--max-lin` m/s and `--max-ang` rad/s, and sent as a base-frame
  `CartesianTwist` at `--rate` Hz (default 100).
- **Gripper.** Button 0 opens to `--open-width`, which the driver clamps to the
  gripper's range. Button 1 closes. Releasing a button holds the current width.
  Drivers without a gripper ignore these commands.
- **Exit.** Ctrl+C idles the arm, then disconnects.
- **Without a device.** `--demo SECS` replaces the SpaceMouse with a scripted
  slow circle in the horizontal plane plus one open/close. Use it to check a
  plugin end to end, e.g. against URSim:

  ```
  python teleop.py ..\..\..\repos\dexforge-ur\target\debug\dexforge_ur_ur5.dll --config "host=127.0.0.1" --demo 6
  ```

The plugin is loaded through the dexhal plugin C ABI (ABI 5, contract 0.4) with
`ctypes`. The driver is given the library's own exported `dexhal_perf_counter`
as its host clock, so its timestamps are on the `time.perf_counter()` timebase.
Reading the device uses `pywinusb`, so device input is Windows only; `--demo`
works anywhere.
