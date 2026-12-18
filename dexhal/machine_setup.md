# Setting up a dexhal / driver machine

How to configure the host that runs dexzero and the arm drivers, so that
state packets arrive and commands leave with low, steady latency. Drivers
hold no threads (workitems item 64): the kernel's per-arm executor thread
does all transport I/O, so host scheduling and NIC latency land directly in
the control loop.

Targets: one-way host jitter well below one controller cycle (2 ms at
500 Hz, 1 ms at 1 kHz), and no missed cycles during a long run.

## Both platforms

- **Dedicated network port per arm network.** Direct cable, or a switch
  carrying only robot traffic; static IP in the controller's subnet. No
  Wi-Fi or VPN on the robot path.
- **Outbound access only.** The UR driver connects out to ports 29999
  (Dashboard), 30001 / 30003 (script) and 30004 (RTDE); nothing listens on the
  host.
- **BIOS.** Disable deep CPU C-states and, if the latency check below still
  shows spikes, SMT / hyper-threading. Keep turbo if it is stable.
- **Measure before and after** with the tools below, then confirm on the arm:
  the driver's round trip (`receive_time − cmd_timestamp_echo`) and
  `diag.dropped_samples` stay small and zero over a long run.

## Windows (10 / 11)

1. **Power plan: High or Ultimate Performance.**
   `powercfg /setactive SCHEME_MIN` (High performance), or create Ultimate
   Performance with
   `powercfg -duplicatescheme e9a42b02-d5df-448d-aa00-03f14749eb61` and
   select it.
2. **Robot NIC** (Device Manager → adapter → Advanced, or PowerShell;
   property names vary by vendor):
   - Interrupt Moderation: Disabled
     (`Set-NetAdapterAdvancedProperty -Name "<nic>" -DisplayName "Interrupt Moderation" -DisplayValue "Disabled"`)
   - Energy Efficient Ethernet / Green Ethernet: Disabled
   - Power management off: `Disable-NetAdapterPowerManagement -Name "<nic>"`
3. **USB** (CAN adapters, SpaceMouse): Power Options → USB selective suspend:
   Disabled.
4. **Process.** Run dexzero at `HIGH_PRIORITY_CLASS` with the executor
   threads at `THREAD_PRIORITY_TIME_CRITICAL` (not `REALTIME_PRIORITY_CLASS`,
   which starves the network stack). Disable power throttling (EcoQoS) for
   the process, or Windows 11 coarsens its timers when the window is in the
   background. Request 1 ms timer resolution (`timeBeginPeriod(1)`) or use
   high-resolution waitable timers.
5. **Background load.** Add Defender exclusions for the build and run
   directories; keep Windows Update and other heavy background tasks out of
   robot sessions.
6. **Check:** [LatencyMon](https://www.resplendence.com/latencymon) for
   DPC / ISR latency. Drivers that show high DPC times (often Wi-Fi, GPU or
   audio) can be updated or disabled.

## Linux

1. **Real-time kernel.** PREEMPT_RT (mainline since 6.12; Ubuntu's real-time
   kernel, or `linux-image-rt-amd64` on Debian).
2. **Real-time permissions** for the user running dexzero (manifests with
   `realtime: true` need `SCHED_FIFO`), in
   `/etc/security/limits.d/99-realtime.conf`:

   ```text
   @realtime  -  rtprio   99
   @realtime  -  memlock  unlimited
   ```

   then `sudo groupadd -f realtime && sudo usermod -aG realtime $USER` and log
   in again.
3. **CPU.** `sudo cpupower frequency-set -g performance`. To keep the CPUs
   out of deep idle states, add `processor.max_cstate=1 intel_idle.max_cstate=1`
   to the kernel command line. Optionally reserve cores for the executor
   threads (`isolcpus=` / `nohz_full=`) and steer the robot NIC's IRQs to a
   neighbouring core.
4. **Socket buffers.** Linux caps `SO_RCVBUF` at `net.core.rmem_max`, so
   raise it for the drivers' batch reads
   (`/etc/sysctl.d/90-dexhal.conf`):

   ```text
   net.core.rmem_max = 4194304
   ```

5. **Robot NIC.** Interrupt coalescing and EEE off:
   `sudo ethtool -C <nic> adaptive-rx off rx-usecs 0 tx-usecs 0` and
   `sudo ethtool --set-eee <nic> eee off` (unsupported options can be
   skipped). Persist them with a NetworkManager dispatcher script or a
   systemd unit.
6. **CAN (SocketCAN).**
   `sudo ip link set can0 type can bitrate 1000000` and
   `sudo ip link set can0 txqueuelen 1000 up`.
7. **Check:** `sudo cyclictest --mlockall --smp --priority=80 --interval=200 --distance=0`
   for a few minutes under normal load; the max latency should be well under
   100 µs on PREEMPT_RT.
