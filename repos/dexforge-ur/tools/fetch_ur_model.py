"""Save a UR arm's model (serial number, kinematics, TCP, payload) as a dexhal model file.

    python fetch_ur_model.py 192.168.1.10 -o ur3e_lab.toml

Reads the serial number from the Dashboard server (port 29999), the
calibrated DH table and the robot type from the controller's primary
interface (port 30001), and the active TCP and payload from RTDE (port 30004).
Name the file in the plugin config (`model=<path>`, e.g. the kernel's
`params = "host=...;model=ur3e_lab.toml"`): the plugin loads it into both its
driver and its planning model, and the driver refuses to connect to an arm
with another serial number, or if the controller's kinematics, TCP or
payload no longer match it. Run this again
after changing the TCP or payload on the pendant, or after recalibrating the
arm.

Standard library only.
"""

from __future__ import annotations

import argparse
import datetime
import math
import socket
import struct
import sys
import time

ROBOT_STATE, KINEMATICS_INFO, CONFIGURATION_DATA, ROBOT_MESSAGE, VERSION = 16, 5, 6, 20, 3
# (robot_type, robot_subtype) -> (name, dexforge-ur plugin)
ROBOTS = {
    (3, 3): ("UR3e", "ur3e"),
    (1, 3): ("UR5e", "ur5"),
    (2, 3): ("UR10e", None),
    (4, 3): ("UR16e", None),
}


def _recv_exact(s: socket.socket, n: int) -> bytes:
    out = b""
    while len(out) < n:
        chunk = s.recv(n - len(out))
        if not chunk:
            raise ConnectionError("the controller closed the connection")
        out += chunk
    return out


def read_primary(host: str, timeout: float = 5.0) -> dict:
    """DH table, robot type and controller version from port 30001."""
    out: dict = {}
    deadline = time.monotonic() + timeout
    with socket.create_connection((host, 30001), timeout=timeout) as s:
        while time.monotonic() < deadline and not ("dh" in out and "robot_type" in out):
            length, kind = struct.unpack(">iB", _recv_exact(s, 5))
            body = _recv_exact(s, length - 5)
            if kind == ROBOT_MESSAGE and len(body) > 10 and body[9] == VERSION:
                n = body[10]
                name = body[11 : 11 + n].decode(errors="replace")
                major, minor = body[11 + n], body[12 + n]
                out["version"] = f"{name} {major}.{minor}"
            if kind != ROBOT_STATE:
                continue
            at = 0
            while at + 5 <= len(body):
                sub_len, sub_kind = struct.unpack_from(">iB", body, at)
                if sub_len < 5:
                    break
                sub = body[at + 5 : at + sub_len]
                if sub_kind == KINEMATICS_INFO and len(sub) >= 24 + 24 * 8 + 4:
                    v = struct.unpack_from(">24d", sub, 24)
                    out["dh"] = {"theta": v[0:6], "a": v[6:12], "d": v[12:18], "alpha": v[18:24]}
                    out["calibration_status"] = struct.unpack_from(">I", sub, 24 + 24 * 8)[0]
                elif sub_kind == CONFIGURATION_DATA and len(sub) >= 53 * 8 + 16:
                    out["robot_type"] = struct.unpack_from(">ii", sub, 53 * 8 + 8)
                at += sub_len
    if "dh" not in out:
        raise RuntimeError("no kinematics from the primary interface")
    return out


def _rtde(s: socket.socket, kind: str, payload: bytes = b"") -> None:
    s.sendall(struct.pack(">HB", len(payload) + 3, ord(kind)) + payload)


def _rtde_reply(s: socket.socket, kind: str) -> bytes:
    while True:
        size, k = struct.unpack(">HB", _recv_exact(s, 3))
        body = _recv_exact(s, size - 3)
        if k == ord(kind):
            return body


def read_rtde(host: str, timeout: float = 5.0) -> dict:
    """The active TCP (UR pose) and payload from port 30004."""
    names = ["tcp_offset", "payload", "payload_cog"]
    with socket.create_connection((host, 30004), timeout=timeout) as s:
        _rtde(s, "V", struct.pack(">H", 2))
        if not _rtde_reply(s, "V")[0]:
            raise RuntimeError("RTDE protocol version 2 refused")
        _rtde(s, "O", struct.pack(">d", 10.0) + ",".join(names).encode())
        reply = _rtde_reply(s, "O")
        types = reply[1:].decode().split(",")
        if types != ["VECTOR6D", "DOUBLE", "VECTOR3D"]:
            raise RuntimeError(f"RTDE outputs refused: {types}")
        _rtde(s, "S")
        if not _rtde_reply(s, "S")[0]:
            raise RuntimeError("RTDE start refused")
        v = struct.unpack_from(">10d", _rtde_reply(s, "U"), 1)
        _rtde(s, "P")
    return {"tcp": v[0:6], "mass": v[6], "cog": v[7:10]}


def read_serial(host: str, timeout: float = 5.0):
    """The arm's serial number from the Dashboard server (PolyScope 5.6+), or None."""
    try:
        with socket.create_connection((host, 29999), timeout=timeout) as s:
            f = s.makefile("rw", encoding="utf-8", newline="\n")
            f.readline()
            f.write("get serial number\n")
            f.flush()
            reply = f.readline().strip()
    except OSError:
        return None
    ok = reply and len(reply) <= 64 and all(c.isascii() and (c.isalnum() or c == "-") for c in reply)
    return reply if ok else None


def rotvec_to_quat(r) -> list:
    angle = math.sqrt(sum(x * x for x in r))
    if angle < 1e-12:
        return [r[0] / 2, r[1] / 2, r[2] / 2, 1.0]
    s = math.sin(angle / 2) / angle
    return [r[0] * s, r[1] * s, r[2] * s, math.cos(angle / 2)]


def _list(values) -> str:
    return "[" + ", ".join(repr(float(v)) for v in values) + "]"


def model_text(host: str, primary: dict, rtde: dict, serial=None) -> str:
    dh = primary["dh"]
    robot, plugin = ROBOTS.get(tuple(primary.get("robot_type", ())), (None, None))
    tcp = rtde["tcp"]
    lines = [
        f"# UR arm model, read from the controller at {host}",
        f"# on {datetime.datetime.now().isoformat(timespec='seconds')} by fetch_ur_model.py.",
        "# Named by the plugin config (model=<path>); the driver refuses to connect",
        "# to another arm (serial number), or if the controller's kinematics, TCP or",
        "# payload differ. Fetch it again after changing them on the pendant.",
        "",
    ]
    if serial:
        lines += ["[identity]", f'serial = "{serial}"', ""]
    else:
        lines += ["# [identity] the controller did not report its serial number", ""]
    lines += [
        "[info]",
        f'robot = "{robot or "unknown"}"',
    ]
    if plugin:
        lines.append(f'plugin = "{plugin}"')
    if "robot_type" in primary:
        lines.append(f"robot_type = {list(primary['robot_type'])}")
    if "version" in primary:
        lines.append(f'controller = "{primary["version"]}"')
    lines.append(f"calibration_status = {primary.get('calibration_status', -1)}")
    lines += [
        "",
        "[kinematics]  # standard DH, base -> flange (m, rad)",
        f"a     = {_list(dh['a'])}",
        f"alpha = {_list(dh['alpha'])}",
        f"d     = {_list(dh['d'])}",
        f"theta = {_list(dh['theta'])}",
        "",
        "[tcp]  # flange -> TCP: x y z (m), qx qy qz qw",
        f"# pendant: {_list(tcp)} (x y z rx ry rz)",
        f"pose = {_list(list(tcp[:3]) + rotvec_to_quat(tcp[3:]))}",
        "",
        "[payload]",
        f"mass = {float(rtde['mass'])!r}  # kg",
        f"com = {_list(rtde['cog'])}  # m, flange frame",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("host", help="controller IP")
    parser.add_argument("-o", "--output", help="file to write (default: print)")
    args = parser.parse_args(argv)
    text = model_text(args.host, read_primary(args.host), read_rtde(args.host), read_serial(args.host))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.output}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
