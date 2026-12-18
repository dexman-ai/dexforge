//! OS socket calls the UR driver needs that `std` lacks. This is the only
//! crate in the repo with `unsafe` code; its API is safe.
//!
//! [`wait`] is `poll` (`WSAPoll` on Windows) on one socket. The driver keeps
//! its RTDE socket non-blocking and waits here instead of using a receive
//! timeout (`SO_RCVTIMEO`): on Windows, after a timed-out receive the stack
//! can hold arriving data for a timer tick (~16 ms) and release it as one
//! burst.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

use std::io;
use std::time::Duration;

/// What to wait for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ready {
    /// Data to read, or the peer closed / an error is pending.
    Read,
    /// Space in the send buffer.
    Write,
}

/// Wait up to `timeout` (rounded up to whole milliseconds) for `socket` to be
/// ready. `Ok(true)`: ready, or an error / hang-up is pending (the next read
/// or write reports it). `Ok(false)`: timed out or interrupted by a signal.
#[cfg(windows)]
pub fn wait(
    socket: &impl std::os::windows::io::AsSocket,
    ready: Ready,
    timeout: Duration,
) -> io::Result<bool> {
    use std::os::windows::io::AsRawSocket;

    #[repr(C)]
    struct WsaPollFd {
        fd: usize,
        events: i16,
        revents: i16,
    }
    const POLLRDNORM: i16 = 0x0100;
    const POLLWRNORM: i16 = 0x0010;

    #[link(name = "ws2_32")]
    extern "system" {
        fn WSAPoll(fds: *mut WsaPollFd, nfds: u32, timeout: i32) -> i32;
        fn WSAGetLastError() -> i32;
    }

    let mut fd = WsaPollFd {
        fd: socket.as_socket().as_raw_socket() as usize,
        events: match ready {
            Ready::Read => POLLRDNORM,
            Ready::Write => POLLWRNORM,
        },
        revents: 0,
    };
    // SAFETY: `fd` is one valid WSAPOLLFD for the call's duration, and the
    // borrowed socket is open (Winsock is initialised: std created it).
    let n = unsafe { WSAPoll(&mut fd, 1, millis(timeout)) };
    if n < 0 {
        // SAFETY: no preconditions; reads this thread's last Winsock error.
        let e = io::Error::from_raw_os_error(unsafe { WSAGetLastError() });
        return interrupted_is_timeout(e);
    }
    Ok(n > 0)
}

/// Wait up to `timeout` (rounded up to whole milliseconds) for `socket` to be
/// ready. `Ok(true)`: ready, or an error / hang-up is pending (the next read
/// or write reports it). `Ok(false)`: timed out or interrupted by a signal.
#[cfg(unix)]
pub fn wait(socket: &impl std::os::fd::AsFd, ready: Ready, timeout: Duration) -> io::Result<bool> {
    use core::ffi::{c_int, c_short};
    use std::os::fd::AsRawFd;

    #[repr(C)]
    struct PollFd {
        fd: c_int,
        events: c_short,
        revents: c_short,
    }
    const POLLIN: c_short = 0x1;
    const POLLOUT: c_short = 0x4;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    type NFds = core::ffi::c_ulong;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    type NFds = core::ffi::c_uint;

    extern "C" {
        fn poll(fds: *mut PollFd, nfds: NFds, timeout: c_int) -> c_int;
    }

    let mut fd = PollFd {
        fd: socket.as_fd().as_raw_fd(),
        events: match ready {
            Ready::Read => POLLIN,
            Ready::Write => POLLOUT,
        },
        revents: 0,
    };
    // SAFETY: `fd` is one valid pollfd for the call's duration, and the
    // borrowed descriptor is open.
    let n = unsafe { poll(&mut fd, 1, millis(timeout)) };
    if n < 0 {
        return interrupted_is_timeout(io::Error::last_os_error());
    }
    Ok(n > 0)
}

fn millis(timeout: Duration) -> i32 {
    timeout.as_micros().div_ceil(1000).min(i32::MAX as u128) as i32
}

fn interrupted_is_timeout(e: io::Error) -> io::Result<bool> {
    if e.kind() == io::ErrorKind::Interrupted {
        Ok(false)
    } else {
        Err(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::Instant;

    #[test]
    fn waits_for_data_and_hang_up() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();

        let t0 = Instant::now();
        assert!(!wait(&client, Ready::Read, Duration::from_millis(20)).unwrap());
        assert!(t0.elapsed() >= Duration::from_millis(15));
        assert!(wait(&client, Ready::Write, Duration::from_millis(20)).unwrap());

        server.write_all(b"x").unwrap();
        assert!(wait(&client, Ready::Read, Duration::from_secs(1)).unwrap());
        let mut b = [0u8; 4];
        assert_eq!((&client).read(&mut b).unwrap(), 1);

        drop(server);
        assert!(wait(&client, Ready::Read, Duration::from_secs(1)).unwrap());
        assert_eq!((&client).read(&mut b).unwrap(), 0);
    }

    #[test]
    fn rounds_up_to_milliseconds() {
        assert_eq!(millis(Duration::ZERO), 0);
        assert_eq!(millis(Duration::from_micros(1)), 1);
        assert_eq!(millis(Duration::from_micros(4001)), 5);
        assert_eq!(millis(Duration::from_secs(u64::MAX)), i32::MAX);
    }
}
