//! The standard [`HostClock`](dexhal::math::HostClock): Python's
//! `time.perf_counter()` timebase, without dependencies.

/// Monotonic seconds on the `time.perf_counter()` timebase:
/// `QueryPerformanceCounter` on Windows, `CLOCK_MONOTONIC` elsewhere. The
/// value is comparable with `time.perf_counter()` in any process on the same
/// machine. Pass it to [`Plugin::create_driver_with_clock`] or to a statically
/// linked driver as its [`HostClock`](dexhal::math::HostClock).
///
/// Every driver library also exports it as [`CLOCK_SYMBOL`], so a non-Rust
/// host (ctypes, C) can pass the library's own clock to `driver_create`.
///
/// [`Plugin::create_driver_with_clock`]: crate::Plugin::create_driver_with_clock
#[export_name = "dexhal_perf_counter"]
pub extern "C" fn perf_counter() -> f64 {
    imp::now()
}

/// Exported name of [`perf_counter`].
pub const CLOCK_SYMBOL: &str = "dexhal_perf_counter";

#[cfg(windows)]
mod imp {
    use std::sync::OnceLock;

    #[link(name = "kernel32")]
    extern "system" {
        fn QueryPerformanceCounter(count: *mut i64) -> i32;
        fn QueryPerformanceFrequency(freq: *mut i64) -> i32;
    }

    fn frequency() -> f64 {
        static FREQ: OnceLock<f64> = OnceLock::new();
        *FREQ.get_or_init(|| {
            let mut f = 0i64;
            // SAFETY: valid out pointer; never fails on Windows XP and later.
            unsafe { QueryPerformanceFrequency(&mut f) };
            f as f64
        })
    }

    pub fn now() -> f64 {
        let mut c = 0i64;
        // SAFETY: valid out pointer; never fails on Windows XP and later.
        unsafe { QueryPerformanceCounter(&mut c) };
        c as f64 / frequency()
    }
}

#[cfg(unix)]
mod imp {
    use core::ffi::{c_int, c_long};

    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: c_long,
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const CLOCK_MONOTONIC: c_int = 6;
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    const CLOCK_MONOTONIC: c_int = 1;

    extern "C" {
        fn clock_gettime(clock: c_int, tp: *mut Timespec) -> c_int;
    }

    pub fn now() -> f64 {
        let mut ts = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: valid out pointer; CLOCK_MONOTONIC is always available.
        unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
        ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
    }
}

#[cfg(test)]
mod tests {
    use super::perf_counter;

    #[test]
    fn is_monotonic_and_advances_in_seconds() {
        let t0 = perf_counter();
        let mut last = t0;
        for _ in 0..10_000 {
            let t = perf_counter();
            assert!(t >= last);
            last = t;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        let dt = perf_counter() - t0;
        assert!((0.019..1.0).contains(&dt), "dt = {dt}");
    }
}
