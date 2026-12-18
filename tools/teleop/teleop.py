"""Drive any dexhal arm plugin with a 3Dconnexion SpaceMouse.

Minimal port of dexware's `data/recorder.py` teleop: the six axes are cubed,
sign-mapped and sent as a base-frame `CartesianTwist`, ramped at dexware's
acceleration limits, one command per arm state sample. Button 0 opens the
gripper and button 1 closes it; releasing a button stops the gripper where it
is. Ctrl+C idles the arm and disconnects. `--record SECS` writes every state
sample with its input and command to a CSV once motion starts.

`--mode wrench` makes the arm compliant while it is driven, as dexware's
teleop was: the twist goes out as the feedforward of a `CartesianWrench`
command with a zero target wrench, so the controller adds the velocity of its
own admittance (`--damping`, `--mass`) to it and the arm can also be guided by
hand. The wrench is tared at start and `--deadband` is set on the driver.

    python teleop.py path/to/plugin.dll --config "host=192.168.1.10"
    python teleop.py path/to/plugin.dll --config "host=127.0.0.1" --demo 5
    python teleop.py path/to/plugin.dll --config "host=192.168.1.10" --record 5
    python teleop.py path/to/plugin.dll --config "host=192.168.1.10" --mode wrench

The plugin is loaded through the dexhal plugin C ABI with ctypes, so the tool
works with any driver plugin and needs no Rust bindings.
"""

import argparse
import csv
import ctypes as C
import math
import sys
import threading
import time
from collections import deque

ABI_VERSION = 8
CONTRACT = (0, 5)

# Wire layout (f64 slots) of the dexhal contract 0.5; see
# dexhal/src/math/contract/wire.rs.
STATE_TCP_POSE = slice(16, 23)
STATE_GRIPPER_WIDTH = 49
STATE_HW_TIMESTAMP = 52
STATE_FAULT_CODE = 54
STATE_OVERRIDE_CODE = 60
CMD_CONTROL_MODE = 0
CMD_TARGET_TWIST = 40
CMD_TARGET_WRENCH = 46
CMD_TASK_FRAME = slice(52, 59)
CMD_TASK_DAMPING_B = 65
CMD_TASK_MASS_M = 71
CMD_GRIPPER_TARGET_WIDTH = 106
CMD_TIMESTAMP = 109
CMD_HW_TIMESTAMP = 110
CARTESIAN_TWIST = 5.0
CARTESIAN_WRENCH = 6.0
TIMEOUT = 6


def _names(*fields):
    out = []
    for name, n in fields:
        out += [name] if n == 1 else [f"{name}{i}" for i in range(n)]
    return out


# CoreState slot names (CoreState::LEN = 64); slots past it are the
# manifest's aux tail, recorded as aux0, aux1, ...
STATE_NAMES = _names(
    ("q", 8), ("qd", 8), ("tcp_pose", 7), ("tcp_twist", 6), ("torques", 8), ("wrench", 6),
    ("in_contact", 1), ("io_digital_in", 1), ("io_analog_in", 4), ("gripper_width", 1),
    ("gripper_force", 1), ("gripper_has_object", 1), ("hw_timestamp", 1), ("robot_mode", 1),
    ("fault_code", 1), ("native_reflex_fired", 1), ("receive_time", 1), ("cmd_timestamp_echo", 1),
    ("gripper_cmd_timestamp_echo", 1), ("speed_scaling", 1), ("override_code", 1),
    ("wrench_valid", 1), ("timestamp", 1), ("timestamp_source", 1),
)

# dexware's front/top-down view mapping of [x, y, z, pitch, roll, yaw].
DEFAULT_SIGNS = "-1,-1,1,-1,1,-1"


# --- plugin host ------------------------------------------------------------

HostClock = C.CFUNCTYPE(C.c_double)


class FfiStr(C.Structure):
    _fields_ = [("ptr", C.POINTER(C.c_char)), ("len", C.c_size_t)]


class FfiResult(C.Structure):
    _fields_ = [("status", C.c_uint32), ("model_error", C.c_uint32), ("fault", FfiStr)]


STATUS = {1: "not supported", 2: "model error", 3: "buffer too small", 4: "fault", 5: "panic", 6: "timeout"}
NOT_SUPPORTED = 1
BUFFER_TOO_SMALL = 3

_drv = C.c_void_p
_buf = C.POINTER(C.c_double)


class VTable(C.Structure):
    # Leading prefix of `PluginVTable`; the rest is not used here.
    _fields_ = [
        ("abi_version", C.c_uint32),
        ("contract_major", C.c_uint32),
        ("contract_minor", C.c_uint32),
        ("contract_patch", C.c_uint32),
        ("driver_create", C.CFUNCTYPE(FfiResult, C.c_char_p, C.c_size_t, HostClock, C.POINTER(_drv))),
        ("driver_destroy", C.CFUNCTYPE(None, _drv)),
        ("driver_manifest", C.c_void_p),
        ("connect", C.CFUNCTYPE(FfiResult, _drv)),
        ("disconnect", C.CFUNCTYPE(FfiResult, _drv)),
        ("read_states", C.CFUNCTYPE(FfiResult, _drv, _buf, C.c_size_t, C.c_double, C.POINTER(C.c_size_t))),
        ("write_command", C.CFUNCTYPE(FfiResult, _drv, _buf, C.c_size_t)),
        ("set_payload", C.c_void_p),
        ("set_tcp_offset", C.c_void_p),
        ("set_gravity", C.c_void_p),
        ("set_calibration", C.c_void_p),
        ("clear_calibration", C.c_void_p),
        ("set_ik_max_joint_step", C.c_void_p),
        ("clear_faults", C.c_void_p),
        ("tare_wrench_native", C.CFUNCTYPE(FfiResult, _drv)),
        ("set_wrench_deadband_native", C.CFUNCTYPE(FfiResult, _drv, C.POINTER(C.c_double * 6))),
    ]


class Arm:
    """One driver instance created from a plugin library."""

    BUF = 4096  # comfortably above any manifest's state/command length

    def __init__(self, path, config):
        self.handle = None
        self.lib = C.CDLL(path)
        entry = self.lib.dexhal_plugin_entry
        entry.restype = C.POINTER(VTable)
        self.vt = entry().contents
        if self.vt.abi_version != ABI_VERSION:
            raise RuntimeError(f"plugin ABI {self.vt.abi_version}, tool expects {ABI_VERSION}")
        if (self.vt.contract_major, self.vt.contract_minor) != CONTRACT:
            raise RuntimeError(
                f"plugin contract {self.vt.contract_major}.{self.vt.contract_minor}, tool expects 0.5"
            )
        # The library's own perf_counter rather than a Python callback, so the
        # driver never needs the GIL.
        self.clock = HostClock(C.cast(self.lib.dexhal_perf_counter, C.c_void_p).value)
        self.state = (C.c_double * self.BUF)(*([math.nan] * self.BUF))
        self.state_len = 64  # CoreState::LEN; grown to the manifest's state_len on first read
        self.cmd = (C.c_double * self.BUF)(*([math.nan] * self.BUF))
        # (mass, damping) of the controller's admittance: `write` then sends
        # the twist as a `CartesianWrench` feedforward
        self.admittance = None
        handle = _drv()
        cfg = config.encode()
        self._check(self.vt.driver_create(cfg, len(cfg), self.clock, C.byref(handle)), "create")
        self.handle = handle

    @staticmethod
    def _check(r, what):
        if r.status:
            text = C.string_at(r.fault.ptr, r.fault.len).decode(errors="replace") if r.fault.len else ""
            raise RuntimeError(f"{what}: {STATUS.get(r.status, r.status)} {text}".rstrip())

    def connect(self):
        self._check(self.vt.connect(self.handle), "connect")

    def disconnect(self):
        self._check(self.vt.disconnect(self.handle), "disconnect")

    def tare_wrench(self):
        """False when the driver has no native tare."""
        r = self.vt.tare_wrench_native(self.handle)
        if r.status == NOT_SUPPORTED:
            return False
        self._check(r, "tare_wrench_native")
        return True

    def set_wrench_deadband(self, deadband):
        """False when the driver applies no deadband of its own."""
        r = self.vt.set_wrench_deadband_native(self.handle, C.byref((C.c_double * 6)(*deadband)))
        if r.status == NOT_SUPPORTED:
            return False
        self._check(r, "set_wrench_deadband_native")
        return True

    def read(self, wait=0.0, collect=None):
        """Drain every pending sample, keeping the newest in `self.state`: a
        one-record buffer, so each call returns 0 or 1. With `wait` > 0 it
        first blocks up to that long for a sample. Each sample is also
        appended to `collect` (a list) when given. Returns the sample count."""
        n = C.c_size_t()
        count = 0
        deadline = self.clock() + wait if wait > 0 else 0.0
        while True:
            r = self.vt.read_states(self.handle, self.state, self.state_len, deadline, C.byref(n))
            if r.status == BUFFER_TOO_SMALL and self.state_len < self.BUF:
                self.state_len += 1  # the aux tail; found once
                continue
            if r.status == TIMEOUT:
                return count
            self._check(r, "read_states")
            deadline = 0.0
            if n.value == 0:
                return count
            count += 1
            if collect is not None:
                collect.append(self.state[: self.state_len])

    def write(self, twist=None, gripper_width=math.nan, hw_timestamp=math.nan):
        """Twist command (with `admittance`, the feedforward of a zero-wrench
        `CartesianWrench`), or idle when `twist` is None. Returns the
        command's `cmd_timestamp` (host clock)."""
        c = self.cmd
        wrench = twist is not None and self.admittance is not None
        if twist is None:
            c[CMD_CONTROL_MODE] = math.nan
        else:
            c[CMD_CONTROL_MODE] = CARTESIAN_WRENCH if wrench else CARTESIAN_TWIST
        for i in range(6):
            c[CMD_TARGET_TWIST + i] = math.nan if twist is None else twist[i]
            c[CMD_TARGET_WRENCH + i] = 0.0 if wrench else math.nan
            c[CMD_TASK_MASS_M + i] = self.admittance[0][i] if wrench else math.nan
            c[CMD_TASK_DAMPING_B + i] = self.admittance[1][i] if wrench else math.nan
        # base axes
        for i in range(CMD_TASK_FRAME.start, CMD_TASK_FRAME.stop):
            c[i] = math.nan
        c[CMD_GRIPPER_TARGET_WIDTH] = gripper_width
        c[CMD_HW_TIMESTAMP] = hw_timestamp
        c[CMD_TIMESTAMP] = stamp = self.clock()
        self._check(self.vt.write_command(self.handle, c, self.BUF), "write_command")
        return stamp

    def close(self):
        if self.handle:
            self.vt.driver_destroy(self.handle)
            self.handle = None


# --- input ------------------------------------------------------------------

VENDORS = (0x046D, 0x256F)  # Logitech-era and current 3Dconnexion


def _int16(lo, hi):
    v = lo | hi << 8
    return v - 0x10000 if v & 0x8000 else v


class SpaceMouse:
    """First 3Dconnexion device found, read with pywinusb (Windows).

    All supported models share one report scheme: report 1 carries x, y, z
    (and, on newer 13-byte reports, pitch, roll, yaw); older devices send the
    rotation in report 2; buttons 0 and 1 are bits 0 and 1 of report 3.
    """

    SIGNS = (1, -1, -1, -1, -1, 1)
    SCALE = 350.0

    def __init__(self):
        import pywinusb.hid as hid

        devs = [d for d in hid.find_all_hid_devices() if d.vendor_id in VENDORS]
        if not devs:
            raise RuntimeError("no 3Dconnexion device found")
        self.axes = [0.0] * 6
        self.buttons = [0, 0]
        self.lock = threading.Lock()
        self.dev = devs[0]
        self.dev.open()
        self.dev.set_raw_data_handler(self._on_report)
        print(f"using {self.dev.product_name}")

    def _set(self, first, data, offset):
        for k in range(3):
            raw = _int16(data[offset + 2 * k], data[offset + 2 * k + 1])
            self.axes[first + k] = self.SIGNS[first + k] * raw / self.SCALE

    def _on_report(self, data):
        with self.lock:
            if data[0] == 1:
                self._set(0, data, 1)
                if len(data) >= 13:
                    self._set(3, data, 7)
            elif data[0] == 2:
                self._set(3, data, 1)
            elif data[0] == 3:
                self.buttons = [data[1] & 1, data[1] >> 1 & 1]

    def read(self):
        """`([x, y, z, pitch, roll, yaw], [button0, button1])`."""
        with self.lock:
            return list(self.axes), list(self.buttons)

    def close(self):
        self.dev.close()


class Demo:
    """Scripted input for checking a plugin without a device: one slow circle
    in the horizontal plane with a gripper open and close along the way."""

    def __init__(self, secs):
        self.t0 = time.perf_counter()
        self.secs = secs

    def read(self):
        t = time.perf_counter() - self.t0
        if t > self.secs:
            raise KeyboardInterrupt
        a = 2 * math.pi * t / self.secs
        axes = [0.5 * math.cos(a), 0.5 * math.sin(a), 0, 0, 0, 0]
        buttons = [int(t < 0.2 * self.secs), int(0.5 * self.secs < t < 0.7 * self.secs)]
        return axes, buttons

    def close(self):
        pass


# --- teleop -----------------------------------------------------------------


def accel_limit(cur, goal, acc, dec, dt):
    """`cur` moved towards `goal` by at most acc * dt, or dec * dt when that
    slows it down; `acc`/`dec` are (linear, angular) pairs, as speedl's a and
    aRot."""
    out = list(cur)
    for k, part in enumerate((slice(0, 3), slice(3, 6))):
        d = [g - c for g, c in zip(goal[part], cur[part])]
        n = math.sqrt(sum(v * v for v in d))
        # slowing: the goal's component along cur is below |cur| (stop, reversal)
        slowing = sum(g * c for g, c in zip(goal[part], cur[part])) < sum(c * c for c in cur[part])
        a = dec[k] if slowing else acc[k]
        s = min(1.0, a * dt / n) if n > 0 else 0.0
        out[part] = [c + s * v for c, v in zip(cur[part], d)]
    return out


class BoxFilter:
    """Moving average over the last `window` seconds of a piecewise-constant
    signal. Applied after accel_limit it turns acceleration steps into ramps
    (jerk <= accel / window) and nulls 1 / window Hz, so ramp corners don't
    ring the arm's structural modes; it delays the command by window / 2."""

    def __init__(self, window, n):
        self.window = window
        self.held = deque()  # (dt, value): value held for dt seconds
        self.sum = [0.0] * n
        self.span = 0.0

    def __call__(self, value, dt):
        if self.window <= 0:
            return list(value)
        self.held.append((dt, list(value)))
        self.span += dt
        self.sum = [s + dt * v for s, v in zip(self.sum, value)]
        while self.span > self.window:
            d, old = self.held[0]
            cut = min(d, self.span - self.window)
            self.sum = [s - cut * v for s, v in zip(self.sum, old)]
            self.span -= cut
            if cut >= d:
                self.held.popleft()
            else:
                self.held[0] = (d - cut, old)
        # before a full window has elapsed, pad with the oldest value
        pad = self.window - self.span
        first = self.held[0][1]
        return [(s + pad * f) / self.window for s, f in zip(self.sum, first)]


class Recorder:
    """Every state sample with the input and command of its loop, from
    `pre` seconds before the first non-zero input for `secs` seconds."""

    CMD_NAMES = (
        ["host_time", "loop_dt", "batch"]
        + _names(("axis", 6), ("button", 2), ("twist_goal", 6), ("twist_cmd", 6))
        + ["gripper_cmd", "cmd_timestamp"]
    )

    def __init__(self, path, secs, pre=0.5):
        self.path, self.secs, self.pre = path, secs, pre
        self.rows = deque()
        self.start = None
        self.done = False

    def add(self, now, samples, cmd):
        if self.done:
            return
        for k, s in enumerate(samples):
            self.rows.append([now, cmd[0], k] + cmd[1:] + list(s))
        if self.start is None:
            while self.rows and self.rows[0][0] < now - self.pre:
                self.rows.popleft()
            if any(abs(a) > 0.05 for a in cmd[1:7]):  # an axis is deflected
                self.start = now
                print(f"recording {self.secs:g} s ...")
        elif now - self.start >= self.secs:
            self.save()

    def save(self):
        if self.done or not self.rows:
            return
        self.done = True
        width = max(len(r) for r in self.rows) - len(self.CMD_NAMES)
        state = STATE_NAMES[:width] + [f"aux{i}" for i in range(width - len(STATE_NAMES))]
        with open(self.path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.CMD_NAMES + state)
            w.writerows(self.rows)
        print(f"recorded {len(self.rows)} samples to {self.path}")


def clamp_norm(v, limit):
    n = math.sqrt(sum(x * x for x in v))
    return [x * limit / n for x in v] if n > limit else list(v)


def run(arm, dev, args, rec):
    signs = [float(s) for s in args.signs.split(",")]
    period = 1.0 / args.rate if args.rate > 0 else 0.0
    # state-paced: at most 1 kHz, for drivers whose read_states never blocks
    pace = period or 0.001
    held = False
    report = 0.0
    ramp = [0.0] * 6
    smooth = BoxFilter(args.smooth, 6)
    last = time.perf_counter()
    nxt = last
    while True:
        samples = [] if rec else None
        # paced by the arm's state stream, or by --rate
        arm.read(wait=0.0 if period else 0.1, collect=samples)
        s = arm.state
        axes, buttons = dev.read()
        now = time.perf_counter()
        dt = min(now - last, 0.05)
        last = now
        # dexware's mapping: cubed axes in m/s and rad/s, speed-capped
        goal = [signs[i] * axes[i] ** 3 for i in range(6)]
        goal = clamp_norm(goal[:3], args.max_lin) + clamp_norm(goal[3:], args.max_ang)
        ramp = accel_limit(
            ramp, goal, (args.max_lin_acc, args.max_ang_acc), (args.max_lin_dec, args.max_ang_dec), dt
        )
        twist = smooth(ramp, dt)
        gripper = math.nan
        if buttons[0] or buttons[1]:
            gripper, held = (args.open_width if buttons[0] else 0.0), True
        elif held:
            # Release: hold the current width (dexware's GripperCmd.Stop).
            gripper, held = s[STATE_GRIPPER_WIDTH], False
        stamp = arm.write(twist, gripper, s[STATE_HW_TIMESTAMP])
        if rec:
            rec.add(now, samples, [dt] + list(axes) + list(buttons) + goal + twist + [gripper, stamp])

        if now - report > 1.0:
            report = now
            pos = " ".join(f"{v:+.3f}" for v in s[STATE_TCP_POSE][:3])
            print(f"tcp {pos}  fault {s[STATE_FAULT_CODE]:.0f}  override {s[STATE_OVERRIDE_CODE]:.0f}")
        nxt = max(nxt + pace, time.perf_counter() - pace)
        time.sleep(max(0.0, nxt - time.perf_counter()))


def _six(parser, flag, text):
    """`force,torque` expanded to six values, or six values as given."""
    try:
        v = [float(x) for x in text.split(",")]
    except ValueError:
        parser.error(f"{flag}: not numbers: {text!r}")
    if len(v) == 2:
        v = [v[0]] * 3 + [v[1]] * 3
    if len(v) != 6 or not all(math.isfinite(x) and x >= 0 for x in v):
        parser.error(f"{flag}: two or six finite values >= 0, not {text!r}")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("plugin", help="dexhal driver plugin library (.dll / .so)")
    p.add_argument("--config", default="", help="driver config blob, e.g. 'host=192.168.1.10'")
    p.add_argument("--rate", type=float, default=0.0, help="command rate (Hz); 0: one command per arm state sample")
    p.add_argument("--max-lin", type=float, default=0.5, help="linear speed limit (m/s)")
    p.add_argument("--max-ang", type=float, default=1.0, help="angular speed limit (rad/s)")
    p.add_argument("--max-lin-acc", type=float, default=1.5, help="linear acceleration limit (m/s^2)")
    p.add_argument("--max-ang-acc", type=float, default=5.0, help="angular acceleration limit (rad/s^2)")
    p.add_argument("--max-lin-dec", type=float, default=4.0, help="linear deceleration limit (m/s^2)")
    p.add_argument("--max-ang-dec", type=float, default=12.0, help="angular deceleration limit (rad/s^2)")
    p.add_argument(
        "--smooth", type=float, default=0.1,
        help="jerk-limiting moving-average window (s) after the accel ramp; 0 disables",
    )
    p.add_argument("--signs", default=DEFAULT_SIGNS, help="per-axis signs for x,y,z,pitch,roll,yaw")
    p.add_argument("--open-width", type=float, default=1.0, help="open-gripper width (m); the driver clamps it")
    p.add_argument("--demo", type=float, metavar="SECS", help="scripted input instead of a SpaceMouse")
    p.add_argument("--record", type=float, metavar="SECS", help="record SECS of every state sample once motion starts")
    p.add_argument("--record-file", default=None, help="CSV path (default teleop_<time>.csv)")
    p.add_argument(
        "--mode", choices=("twist", "wrench"), default="twist",
        help="twist: stiff CartesianTwist; wrench: compliant CartesianWrench, also guidable by hand",
    )
    p.add_argument(
        "--damping", default="5,0.2",
        help="wrench mode: admittance damping, N s/m and N m s/rad (force,torque or six values); "
        "the default is dexware's admittance 1",
    )
    p.add_argument(
        "--mass", default="1,0.04",
        help="wrench mode: admittance mass, kg and kg m^2 (force,torque or six values); keep it well above "
        "the tool's mass, or the tool's inertia in the force reading makes the arm buzz",
    )
    p.add_argument(
        "--deadband", default="3,0.5",
        help="wrench mode: external-wrench deadband, N and N m (force,torque or six values)",
    )
    args = p.parse_args()
    admittance = deadband = None
    if args.mode == "wrench":
        admittance = (_six(p, "--mass", args.mass), _six(p, "--damping", args.damping))
        deadband = _six(p, "--deadband", args.deadband)

    rec = None
    if args.record:
        path = args.record_file or time.strftime("teleop_%Y%m%d_%H%M%S.csv")
        rec = Recorder(path, args.record)
    dev = Demo(args.demo) if args.demo else SpaceMouse()
    arm = Arm(args.plugin, args.config)
    try:
        arm.connect()
        try:
            if admittance:
                # at rest after connect: the start pose is the zero wrench
                if not arm.tare_wrench():
                    print("warning: the driver has no native wrench tare")
                if not arm.set_wrench_deadband(deadband):
                    print("warning: the driver applies no wrench deadband")
                arm.admittance = admittance
            run(arm, dev, args, rec)
        except KeyboardInterrupt:
            pass
        finally:
            arm.write()
            arm.disconnect()
    finally:
        arm.close()
        dev.close()
        if rec:
            rec.save()


if __name__ == "__main__":
    sys.exit(main())
