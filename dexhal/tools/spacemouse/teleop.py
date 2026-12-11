"""Drive any dexhal arm plugin with a 3Dconnexion SpaceMouse.

Minimal port of dexware's `data/recorder.py` teleop: the six axes are cubed,
sign-mapped and sent as a base-frame `CartesianTwist`. Button 0 opens the
gripper and button 1 closes it; releasing a button stops the gripper where it
is. Ctrl+C idles the arm and disconnects.

    python teleop.py path/to/plugin.dll --config "host=192.168.1.10"
    python teleop.py path/to/plugin.dll --config "host=127.0.0.1" --demo 5

The plugin is loaded through the dexhal plugin C ABI with ctypes, so the tool
works with any driver plugin and needs no Rust bindings.
"""

import argparse
import ctypes as C
import math
import sys
import threading
import time

ABI_VERSION = 6
CONTRACT = (0, 5)

# Wire layout (f64 slots) of the dexhal contract 0.5; see
# dexhal/src/math/contract/wire.rs.
STATE_TCP_POSE = slice(16, 23)
STATE_GRIPPER_WIDTH = 49
STATE_FAULT_CODE = 54
STATE_OVERRIDE_CODE = 60
CMD_CONTROL_MODE = 0
CMD_TARGET_TWIST = 40
CMD_GRIPPER_TARGET_WIDTH = 106
CARTESIAN_TWIST = 5.0

# dexware's front/top-down view mapping of [x, y, z, pitch, roll, yaw].
DEFAULT_SIGNS = "-1,-1,1,-1,1,-1"


# --- plugin host ------------------------------------------------------------

HostClock = C.CFUNCTYPE(C.c_double)


class FfiStr(C.Structure):
    _fields_ = [("ptr", C.POINTER(C.c_char)), ("len", C.c_size_t)]


class FfiResult(C.Structure):
    _fields_ = [("status", C.c_uint32), ("model_error", C.c_uint32), ("fault", FfiStr)]


STATUS = {1: "not supported", 2: "model error", 3: "buffer too small", 4: "fault", 5: "panic", 6: "timeout"}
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
        self.state = (C.c_double * self.BUF)()
        self.state_len = 64  # CoreState::LEN; grown to the manifest's state_len on first read
        self.cmd = (C.c_double * self.BUF)(*([math.nan] * self.BUF))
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

    def read(self):
        """Drain every pending sample (non-blocking), keeping the newest in
        `self.state`: a one-record buffer, so each call returns 0 or 1."""
        n = C.c_size_t()
        while True:
            r = self.vt.read_states(self.handle, self.state, self.state_len, 0.0, C.byref(n))
            if r.status == BUFFER_TOO_SMALL and self.state_len < self.BUF:
                self.state_len += 1  # the aux tail; found once
                continue
            self._check(r, "read_states")
            if n.value == 0:
                return self.state

    def write(self, twist=None, gripper_width=math.nan):
        """Twist command, or idle when `twist` is None."""
        c = self.cmd
        c[CMD_CONTROL_MODE] = math.nan if twist is None else CARTESIAN_TWIST
        for i in range(6):
            c[CMD_TARGET_TWIST + i] = math.nan if twist is None else twist[i]
        c[CMD_GRIPPER_TARGET_WIDTH] = gripper_width
        self._check(self.vt.write_command(self.handle, c, self.BUF), "write_command")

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


def run(arm, dev, args):
    signs = [float(s) for s in args.signs.split(",")]
    scale = [args.max_lin] * 3 + [args.max_ang] * 3
    period = 1.0 / args.rate
    held = False
    report = 0.0
    nxt = time.perf_counter()
    while True:
        s = arm.read()
        axes, buttons = dev.read()
        twist = [scale[i] * signs[i] * max(-1.0, min(1.0, axes[i])) ** 3 for i in range(6)]
        gripper = math.nan
        if buttons[0] or buttons[1]:
            gripper, held = (args.open_width if buttons[0] else 0.0), True
        elif held:
            # Release: hold the current width (dexware's GripperCmd.Stop).
            gripper, held = s[STATE_GRIPPER_WIDTH], False
        arm.write(twist, gripper)

        now = time.perf_counter()
        if now - report > 1.0:
            report = now
            pos = " ".join(f"{v:+.3f}" for v in s[STATE_TCP_POSE][:3])
            print(f"tcp {pos}  fault {s[STATE_FAULT_CODE]:.0f}  override {s[STATE_OVERRIDE_CODE]:.0f}")
        nxt += period
        time.sleep(max(0.0, nxt - time.perf_counter()))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("plugin", help="dexhal driver plugin library (.dll / .so)")
    p.add_argument("--config", default="", help="driver config blob, e.g. 'host=192.168.1.10'")
    p.add_argument("--rate", type=float, default=100.0, help="command rate (Hz)")
    p.add_argument("--max-lin", type=float, default=0.1, help="full-deflection speed (m/s)")
    p.add_argument("--max-ang", type=float, default=0.5, help="full-deflection angular speed (rad/s)")
    p.add_argument("--signs", default=DEFAULT_SIGNS, help="per-axis signs for x,y,z,pitch,roll,yaw")
    p.add_argument("--open-width", type=float, default=1.0, help="open-gripper width (m); the driver clamps it")
    p.add_argument("--demo", type=float, metavar="SECS", help="scripted input instead of a SpaceMouse")
    args = p.parse_args()

    dev = Demo(args.demo) if args.demo else SpaceMouse()
    arm = Arm(args.plugin, args.config)
    try:
        arm.connect()
        try:
            run(arm, dev, args)
        except KeyboardInterrupt:
            pass
        finally:
            arm.write()
            arm.disconnect()
    finally:
        arm.close()
        dev.close()


if __name__ == "__main__":
    sys.exit(main())
