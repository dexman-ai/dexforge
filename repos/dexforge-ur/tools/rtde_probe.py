"""Read the UR RTDE output stream in a plain loop and report receive pauses.

Diagnostic for packets that reach the host in bursts. Each packet's
controller `timestamp` is compared with the host time `recv` returned it. It
never loads a control script, so it never moves the arm: `--send` writes zeros
to the driver's input registers and all-zero I/O masks.

By default it is a bare blocking read loop on `timestamp`. Options add the
driver's differences one at a time:

    --outputs driver   the driver's full output recipe
    --send             one input packet (the driver's input recipe) per cycle
    --read driver      non-blocking drain, then a blocking wait with a 4 ms
                       SO_RCVTIMEO, toggled every cycle like the driver
    --read poll        the same drain-then-wait cycle, but the socket stays
                       non-blocking and the wait is select() (no SO_RCVTIMEO)
    --rcvbuf 4194304   the driver's receive buffer

    python tools/rtde_probe.py 192.168.0.2 --seconds 60 [--csv out.csv]
"""

import argparse
import collections
import os
import select
import socket
import struct
import sys
import time

PORT = 30004
VERSION, SETUP_OUTPUTS, SETUP_INPUTS = b"V", b"O", b"I"
START, PAUSE, DATA, TEXT = b"S", b"P", b"U", b"M"

# Mirrors rust/src/ur/driver.rs OUTPUTS / output_names / input_names.
DRIVER_OUTPUTS = [
    "timestamp", "actual_q", "actual_qd", "actual_current", "actual_TCP_pose",
    "actual_TCP_speed", "actual_TCP_force", "joint_temperatures", "robot_mode",
    "safety_mode", "runtime_state", "speed_scaling", "actual_digital_input_bits",
    "standard_analog_input0", "standard_analog_input1", "payload", "payload_cog",
    "tcp_offset",
] + [f"output_int_register_{r}" for r in range(24, 44)] \
  + [f"output_double_register_{r}" for r in range(24, 38)]
DRIVER_INPUTS = [f"input_int_register_{r}" for r in range(24, 35)] \
  + [f"input_double_register_{r}" for r in range(24, 48)] + [
    "standard_digital_output_mask", "standard_digital_output",
    "configurable_digital_output_mask", "configurable_digital_output",
    "standard_analog_output_mask", "standard_analog_output_type",
    "standard_analog_output_0", "standard_analog_output_1",
]
PACK = {"INT32": "i", "UINT32": "I", "UINT8": "B", "DOUBLE": "d"}


def send(sock, kind, payload=b""):
    sock.sendall(struct.pack(">HB", 3 + len(payload), kind[0]) + payload)


def recv_packet(sock, buf):
    """Next (kind, payload); `buf` keeps the unparsed bytes."""
    while True:
        if len(buf) >= 3:
            size = struct.unpack_from(">H", buf)[0]
            if len(buf) >= size:
                kind, payload = buf[2:3], bytes(buf[3:size])
                del buf[:size]
                if kind != TEXT:
                    return kind, payload
                continue
        chunk = sock.recv(65536)
        if not chunk:
            raise ConnectionError("RTDE connection closed")
        buf += chunk


def setup(sock, freq, outputs, inputs):
    """Returns (unparsed bytes, input recipe id, input struct format)."""
    buf = bytearray()
    send(sock, VERSION, struct.pack(">H", 2))
    kind, payload = recv_packet(sock, buf)
    if kind != VERSION or not payload[0]:
        sys.exit("controller refused RTDE protocol 2")
    send(sock, SETUP_OUTPUTS, struct.pack(">d", freq) + ",".join(outputs).encode())
    kind, payload = recv_packet(sock, buf)
    types = payload[1:].decode().split(",")
    if kind != SETUP_OUTPUTS or types[0] != "DOUBLE" or len(types) != len(outputs):
        sys.exit(f"output setup failed: {payload[1:]!r}")
    in_id, in_fmt = None, None
    if inputs:
        send(sock, SETUP_INPUTS, ",".join(inputs).encode())
        kind, payload = recv_packet(sock, buf)
        types = payload[1:].decode().split(",")
        bad = [f"{n}={t}" for n, t in zip(inputs, types) if t not in PACK]
        if kind != SETUP_INPUTS or not payload[0] or bad:
            sys.exit(f"input setup failed: {bad or payload[1:]!r}")
        in_id, in_fmt = payload[0], ">B" + "".join(PACK[t] for t in types)
    send(sock, START)
    while True:
        kind, payload = recv_packet(sock, buf)
        if kind == START:
            if not payload[0]:
                sys.exit("controller refused to start the RTDE stream")
            return buf, in_id, in_fmt


def set_rcvtimeo(sock, seconds):
    if sys.platform == "win32":
        val = struct.pack("I", max(1, round(seconds * 1e3)))
    else:
        val = struct.pack("ll", int(seconds), int(seconds % 1 * 1e6))
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, val)


def is_timeout(e):
    return isinstance(e, (BlockingIOError, TimeoutError)) or getattr(e, "winerror", None) in (10035, 10060)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("host", nargs="?", default=os.environ.get("UR_REAL"))
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--freq", type=float, default=500.0)
    ap.add_argument("--pause-ms", type=float, default=5.0, help="report receive gaps above this")
    ap.add_argument("--csv", help="write recv_time,hw_timestamp,recv_call per packet")
    ap.add_argument("--outputs", choices=["timestamp", "driver"], default="timestamp")
    ap.add_argument("--send", action="store_true", help="send one input packet per cycle")
    ap.add_argument("--read", choices=["blocking", "driver", "poll"], default="blocking")
    ap.add_argument("--wait-ms", type=float, default=4.0, help="SO_RCVTIMEO for --read driver")
    ap.add_argument("--rcvbuf", type=int, help="SO_RCVBUF, set before connecting")
    a = ap.parse_args()
    if not a.host:
        sys.exit("pass the controller address or set UR_REAL")

    addr = socket.getaddrinfo(a.host, PORT, type=socket.SOCK_STREAM)[0]
    sock = socket.socket(addr[0], addr[1], addr[2])
    if a.rcvbuf:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, a.rcvbuf)
    sock.settimeout(5.0)
    sock.connect(addr[4])
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    outputs = DRIVER_OUTPUTS if a.outputs == "driver" else ["timestamp"]
    buf, in_id, in_fmt = setup(sock, a.freq, outputs, DRIVER_INPUTS if a.send else None)
    sock.settimeout(None)
    period = 1.0 / a.freq
    print(f"outputs {a.outputs} ({len(outputs)} fields), send {a.send}, read {a.read}, "
          f"rcvbuf {sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)}")

    rows = []  # (recv_time, hw_timestamp, recv call index)
    calls = sent = 0
    zeros = [0] * (len(in_fmt) - 2) if in_fmt else []

    def take(chunk, now):
        nonlocal calls
        if not chunk:
            raise ConnectionError("RTDE connection closed")
        calls += 1
        buf.extend(chunk)
        n = 0
        while len(buf) >= 3 and len(buf) >= struct.unpack_from(">H", buf)[0]:
            size = struct.unpack_from(">H", buf)[0]
            if buf[2:3] == DATA:
                rows.append((now, struct.unpack_from(">d", buf, 4)[0], calls))
                n += 1
            del buf[:size]
        return n

    def command():
        nonlocal sent
        if in_fmt:
            sent += 1
            # input_int_register_24 counts commands, like the driver's cmd timestamp.
            send(sock, DATA, struct.pack(in_fmt, in_id, sent & 0x7FFFFFFF, *zeros[1:]))

    end = time.perf_counter() + a.seconds
    try:
        while time.perf_counter() < end:
            if a.read == "blocking":
                if take(sock.recv(65536), time.perf_counter()):
                    command()
                continue
            # Driver pattern: drain without blocking, command, then wait.
            got = 0
            sock.setblocking(False)
            while True:
                try:
                    chunk = sock.recv(65536)
                except OSError as e:
                    if is_timeout(e):
                        break
                    raise
                got += take(chunk, time.perf_counter())
            if got:
                command()
            if a.read == "poll":
                if select.select([sock], [], [], a.wait_ms * 1e-3)[0]:
                    if take(sock.recv(65536), time.perf_counter()):
                        command()
                continue
            sock.setblocking(True)
            set_rcvtimeo(sock, a.wait_ms * 1e-3)
            try:
                if take(sock.recv(65536), time.perf_counter()):
                    command()
            except OSError as e:
                if not is_timeout(e):
                    raise
    finally:
        try:
            send(sock, PAUSE)
        finally:
            sock.close()

    if len(rows) < 2:
        sys.exit("no data received")
    lost = sum(max(0, round((b[1] - a_[1]) / period) - 1) for a_, b in zip(rows, rows[1:]))
    per_call = collections.Counter(collections.Counter(r[2] for r in rows).values())
    gaps = [(b[0] - a_[0], i + 1) for i, (a_, b) in enumerate(zip(rows, rows[1:]))]
    pauses = [(g, i) for g, i in gaps if g * 1e3 > a.pause_ms]

    span = rows[-1][1] - rows[0][1]
    print(f"{len(rows)} packets over {span:.1f} s controller time, {lost} cycles missing in the stream")
    if a.send:
        print(f"{sent} input packets sent")
    print(f"packets per recv call: {dict(sorted(per_call.items()))}")
    print(f"receive gaps > {a.pause_ms:g} ms: {len(pauses)}"
          + (f", max {max(pauses)[0] * 1e3:.1f} ms" if pauses else ""))
    hist = collections.Counter(min(int(g * 1e3), 20) for g, _ in gaps)
    print("receive gap histogram (ms: count):",
          ", ".join(f"{k}{'+' if k == 20 else ''}: {v}" for k, v in sorted(hist.items())))
    for g, i in pauses[:10]:
        burst = sum(1 for r in rows[i:] if r[2] == rows[i][2])
        print(f"  t {rows[i][1] - rows[0][1]:8.3f} s: {g * 1e3:5.1f} ms pause, then {burst} packets in one recv")

    if a.csv:
        os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
        with open(a.csv, "w") as f:
            f.write("recv_time,hw_timestamp,recv_call\n")
            f.writelines(f"{r[0]:.6f},{r[1]:.6f},{r[2]}\n" for r in rows)


if __name__ == "__main__":
    main()
