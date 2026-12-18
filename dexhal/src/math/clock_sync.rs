//! Mapping the controller clock onto the host clock.
//!
//! A driver reports each sample's controller time
//! ([`CoreState::hw_timestamp`](super::contract::CoreState::hw_timestamp))
//! and the host time it received or read the sample
//! ([`CoreState::receive_time`](super::contract::CoreState::receive_time)).
//! The receive time adds transport delay, read batching and scheduling jitter,
//! all non-negative, so `d = receive_time − hw_timestamp` lies on or above a
//! line `offset + rate · hw_timestamp` whose floor is the minimum one-way
//! delay. [`ClockSync`] fits that lower envelope over a sliding window and maps
//! controller time onto the host clock.
//!
//! The fit is the linear program of Moon, Skelly & Towsley (1999): minimise
//! `Σ (d_i − line(x_i))` subject to `line(x_i) ≤ d_i`. The objective equals
//! `n · (d̄ − line(x̄))`, so the optimum is the lower-convex-hull edge spanning
//! the mean `x̄`. To bound the work it runs on one minimum per bucket of
//! controller time (detrended by the current rate estimate), refitting when a
//! bucket closes. A plain windowed minimum would be biased by
//! `rate × window`.
//!
//! The mapped time carries a constant bias equal to the minimum one-way delay
//! (0.1–0.3 ms on a LAN). It works one-way, at any read rate, without the
//! command echo; the echo round trip is only tracked as a diagnostic.

use super::contract::{timestamp_source, ArmError, CoreStateViewMut};

/// Number of bucket minima in the sliding window.
pub const CLOCK_SYNC_CAPACITY: usize = 64;

/// [`ClockSync`] tuning. All durations are in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockSyncConfig {
    /// Controller time per bucket; the window is
    /// `bucket × `[`CLOCK_SYNC_CAPACITY`] (32 s by default).
    pub bucket: f64,
    /// Controller time spanned by the window before the mapping is valid
    /// (pins the rate).
    pub min_span: f64,
    /// A sample this far below the fitted floor, or 3 consecutive buckets
    /// whose minimum is this far above it, re-seed the fit (controller
    /// restart, dropped cycles, route change).
    pub jump_tolerance: f64,
    /// Fraction of elapsed time by which the output may deviate from the
    /// mapped time while absorbing a refit or a fallback switch, so the output
    /// slews instead of stepping.
    pub slew_rate: f64,
}

impl ClockSyncConfig {
    pub const DEFAULT: ClockSyncConfig = ClockSyncConfig {
        bucket: 0.5,
        min_span: 3.0,
        jump_tolerance: 0.02,
        slew_rate: 0.01,
    };
}

impl Default for ClockSyncConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One stamped sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stamp {
    /// Host-clock time of the sample ([`CoreState::timestamp`](super::contract::CoreState::timestamp)).
    pub time: f64,
    /// One of [`timestamp_source`].
    pub source: f64,
}

/// [`ClockSync`] diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockSyncStats {
    /// The mapping is valid (`timestamp_source` is `MAPPED`).
    pub valid: bool,
    /// `host − controller` time (s) at the latest sample, including the
    /// minimum one-way delay; `NAN` while not valid.
    pub offset: f64,
    /// Controller clock rate error against the host clock, in ppm (positive:
    /// the controller clock runs slow); `NAN` while not valid.
    pub rate_ppm: f64,
    /// Latest sample's delay above the fitted floor (s); `NAN` while not
    /// valid.
    pub residual: f64,
    /// Correction still being slewed out of the output (s).
    pub correction: f64,
    /// Smallest echo round trip seen (s); `NAN` without an echo.
    pub min_round_trip: f64,
    /// Times the fit was re-seeded after a jump.
    pub reseeds: u32,
}

#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    d: f64,
}

#[derive(Clone, Copy, Debug)]
struct Line {
    x: f64,
    d: f64,
    rate: f64,
}

impl Line {
    fn at(&self, x: f64) -> f64 {
        self.d + self.rate * (x - self.x)
    }
}

const NO_POINT: Point = Point {
    x: f64::NAN,
    d: f64::NAN,
};

/// Lower-envelope estimator of the controller-to-host clock mapping; one per
/// arm. `no_std`, fixed capacity, no allocation.
#[derive(Clone, Debug)]
pub struct ClockSync {
    config: ClockSyncConfig,
    /// First `hw_timestamp`; `x = hw_timestamp − origin` keeps precision.
    origin: f64,
    ring: [Point; CLOCK_SYNC_CAPACITY],
    head: usize,
    len: usize,
    bucket_start: f64,
    bucket_min: Point,
    bucket_min_residual: f64,
    high_buckets: u32,
    line: Option<Line>,
    last_x: f64,
    last_mapped: bool,
    last_raw: f64,
    last_out: f64,
    correction: f64,
    residual: f64,
    min_round_trip: f64,
    reseeds: u32,
}

impl Default for ClockSync {
    fn default() -> Self {
        Self::new(ClockSyncConfig::DEFAULT)
    }
}

impl ClockSync {
    pub const fn new(config: ClockSyncConfig) -> Self {
        ClockSync {
            config,
            origin: f64::NAN,
            ring: [NO_POINT; CLOCK_SYNC_CAPACITY],
            head: 0,
            len: 0,
            bucket_start: f64::NAN,
            bucket_min: NO_POINT,
            bucket_min_residual: f64::INFINITY,
            high_buckets: 0,
            line: None,
            last_x: f64::NAN,
            last_mapped: false,
            last_raw: f64::NAN,
            last_out: f64::NAN,
            correction: 0.0,
            residual: f64::NAN,
            min_round_trip: f64::NAN,
            reseeds: 0,
        }
    }

    /// Forget everything (new connection).
    pub fn reset(&mut self) {
        *self = Self::new(self.config);
    }

    /// Whether the mapping is valid.
    pub fn is_valid(&self) -> bool {
        self.line.is_some()
    }

    /// `hw_timestamp` mapped onto the host clock with the current fit (no
    /// slewing); `None` while not valid.
    pub fn map(&self, hw_timestamp: f64) -> Option<f64> {
        let line = self.line?;
        hw_timestamp
            .is_finite()
            .then(|| hw_timestamp + line.at(hw_timestamp - self.origin))
    }

    /// Record an echo round trip (`receive_time − cmd_timestamp_echo`);
    /// non-finite or negative values are ignored.
    pub fn observe_round_trip(&mut self, round_trip: f64) {
        if round_trip.is_finite() && round_trip >= 0.0 && !(round_trip >= self.min_round_trip) {
            self.min_round_trip = round_trip;
        }
    }

    pub fn stats(&self) -> ClockSyncStats {
        let (offset, rate_ppm) = match self.line {
            Some(l) => (l.at(self.last_x), l.rate * 1e6),
            None => (f64::NAN, f64::NAN),
        };
        ClockSyncStats {
            valid: self.line.is_some(),
            offset,
            rate_ppm,
            residual: if self.line.is_some() { self.residual } else { f64::NAN },
            correction: self.correction,
            min_round_trip: self.min_round_trip,
            reseeds: self.reseeds,
        }
    }

    /// Feed one sample and return its host-clock time. Samples must be fed in
    /// the order the controller produced them. The time is `receive_time`
    /// until the mapping is valid, or whenever `hw_timestamp` is `NAN`; it
    /// never decreases.
    pub fn update(&mut self, hw_timestamp: f64, receive_time: f64) -> Stamp {
        if !receive_time.is_finite() {
            return Stamp {
                time: f64::NAN,
                source: timestamp_source::RECEIVE_TIME,
            };
        }
        if !hw_timestamp.is_finite() {
            if self.last_mapped {
                self.correction += self.last_raw - receive_time;
            }
            self.last_mapped = false;
            return self.emit(receive_time, timestamp_source::RECEIVE_TIME);
        }
        if self.origin.is_nan() {
            self.origin = hw_timestamp;
        }
        let x = hw_timestamp - self.origin;
        let d = receive_time - hw_timestamp;
        if x < self.last_x {
            self.reseed();
        }
        let mut residual = f64::NAN;
        if let Some(line) = self.line {
            residual = d - line.at(x);
            if residual < -self.config.jump_tolerance {
                self.reseed();
                residual = f64::NAN;
            }
        }
        // What the output would be without this sample's refit. After a
        // reseed the old line no longer describes `hw_timestamp`, so the output
        // falls back to `receive_time` and only the monotonic clamp applies.
        let old_raw = match self.line {
            Some(l) if self.last_mapped => hw_timestamp + l.at(x),
            _ => receive_time,
        };
        self.residual = residual;
        self.add_point(Point { x, d }, residual);
        self.last_x = x;
        let (raw, source) = match self.line {
            Some(l) => (hw_timestamp + l.at(x), timestamp_source::MAPPED),
            None => (receive_time, timestamp_source::RECEIVE_TIME),
        };
        self.correction += old_raw - raw;
        self.last_mapped = self.line.is_some();
        self.emit(raw, source)
    }

    /// Read `hw_timestamp`, `receive_time` and `cmd_timestamp_echo` from a
    /// `CoreState` buffer and write `timestamp` and `timestamp_source`.
    pub fn stamp_state(&mut self, state: &mut [f64]) -> Result<Stamp, ArmError> {
        let mut view = CoreStateViewMut::new(state)?;
        let (hw, receive, echo) = {
            let v = view.as_view();
            (v.hw_timestamp(), v.receive_time(), v.cmd_timestamp_echo())
        };
        self.observe_round_trip(receive - echo);
        let stamp = self.update(hw, receive);
        *view.timestamp() = stamp.time;
        *view.timestamp_source() = stamp.source;
        Ok(stamp)
    }

    fn emit(&mut self, raw: f64, source: f64) -> Stamp {
        if self.last_raw.is_finite() {
            let step = (raw - self.last_raw).abs() * self.config.slew_rate;
            self.correction -= self.correction.clamp(-step, step);
        }
        self.last_raw = raw;
        let mut time = raw + self.correction;
        if time < self.last_out {
            time = self.last_out;
        }
        self.last_out = time;
        Stamp { time, source }
    }

    fn reseed(&mut self) {
        self.head = 0;
        self.len = 0;
        self.bucket_min = NO_POINT;
        self.bucket_min_residual = f64::INFINITY;
        self.high_buckets = 0;
        self.line = None;
        self.last_x = f64::NAN;
        self.reseeds += 1;
    }

    fn add_point(&mut self, p: Point, residual: f64) {
        if self.bucket_min.x.is_nan() {
            self.start_bucket(p, residual);
            return;
        }
        if p.x - self.bucket_start >= self.config.bucket {
            self.close_bucket();
            self.start_bucket(p, residual);
            return;
        }
        let rate = self.line.map_or(0.0, |l| l.rate);
        if p.d - rate * p.x < self.bucket_min.d - rate * self.bucket_min.x {
            self.bucket_min = p;
        }
        if residual < self.bucket_min_residual {
            self.bucket_min_residual = residual;
        }
    }

    fn start_bucket(&mut self, p: Point, residual: f64) {
        self.bucket_start = p.x;
        self.bucket_min = p;
        self.bucket_min_residual = if residual.is_nan() {
            f64::INFINITY
        } else {
            residual
        };
    }

    fn close_bucket(&mut self) {
        let slot = (self.head + self.len) % CLOCK_SYNC_CAPACITY;
        self.ring[slot] = self.bucket_min;
        if self.len < CLOCK_SYNC_CAPACITY {
            self.len += 1;
        } else {
            self.head = (self.head + 1) % CLOCK_SYNC_CAPACITY;
        }
        if self.line.is_some() {
            let high = self.bucket_min_residual.is_finite()
                && self.bucket_min_residual > self.config.jump_tolerance;
            self.high_buckets = if high { self.high_buckets + 1 } else { 0 };
            if self.high_buckets >= 3 {
                self.reseed();
                return;
            }
        }
        self.refit();
    }

    fn refit(&mut self) {
        let point = |i: usize| self.ring[(self.head + i) % CLOCK_SYNC_CAPACITY];
        let n = self.len;
        if n < 3 || point(n - 1).x - point(0).x < self.config.min_span {
            self.line = None;
            return;
        }
        let mut hull = [NO_POINT; CLOCK_SYNC_CAPACITY];
        let mut h = 0;
        let mut x_sum = 0.0;
        for i in 0..n {
            let p = point(i);
            x_sum += p.x;
            while h >= 2 {
                let (o, a) = (hull[h - 2], hull[h - 1]);
                let cross = (a.x - o.x) * (p.d - o.d) - (a.d - o.d) * (p.x - o.x);
                if cross > 0.0 {
                    break;
                }
                h -= 1;
            }
            hull[h] = p;
            h += 1;
        }
        let x_mean = x_sum / n as f64;
        let mut i = 0;
        while i + 2 < h && hull[i + 1].x < x_mean {
            i += 1;
        }
        let (a, b) = (hull[i], hull[i + 1]);
        let rate = (b.d - a.d) / (b.x - a.x);
        if !rate.is_finite() {
            self.line = None;
            return;
        }
        self.line = Some(Line {
            x: x_mean,
            d: a.d + rate * (x_mean - a.x),
            rate,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::contract::CoreState;

    struct Rng(u64);

    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }

        /// Exponential jitter with the given mean.
        fn jitter(&mut self, mean: f64) -> f64 {
            -mean * libm::log(self.uniform())
        }
    }

    const FLOOR: f64 = 2e-4;

    /// Feed a stream sampled every `period` s of true (host) time and check
    /// that every output is monotonic; returns the max mapping error over
    /// `settled..` against `t + floor(t)`.
    fn run(
        clock: &mut ClockSync,
        seconds: f64,
        period: f64,
        hw_of: impl Fn(f64) -> f64,
        mut receive_of: impl FnMut(f64, &mut Rng) -> f64,
        floor_of: impl Fn(f64) -> f64,
        settled: f64,
    ) -> f64 {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut last = f64::NEG_INFINITY;
        let mut worst: f64 = 0.0;
        let n = (seconds / period) as usize;
        for k in 0..n {
            let t = 1000.0 + k as f64 * period;
            let stamp = clock.update(hw_of(t), receive_of(t, &mut rng));
            assert!(stamp.time >= last, "not monotonic at t = {t}");
            last = stamp.time;
            if t - 1000.0 >= settled {
                assert_eq!(stamp.source, timestamp_source::MAPPED, "t = {t}");
                worst = worst.max((stamp.time - (t + floor_of(t))).abs());
            }
        }
        worst
    }

    #[test]
    fn starts_on_receive_time_then_maps() {
        let mut clock = ClockSync::default();
        let s = clock.update(5.0, 100.0);
        assert_eq!((s.time, s.source), (100.0, timestamp_source::RECEIVE_TIME));
        assert!(!clock.is_valid() && clock.stats().offset.is_nan());
        let s = clock.update(f64::NAN, 100.1);
        assert_eq!((s.time, s.source), (100.1, timestamp_source::RECEIVE_TIME));
        assert!(clock.update(5.2, f64::NAN).time.is_nan());

        let mut clock = ClockSync::default();
        let mut valid_at = f64::NAN;
        for k in 0..3000 {
            let t = k as f64 * 0.002;
            let s = clock.update(t, t + FLOOR);
            if s.source == timestamp_source::MAPPED && valid_at.is_nan() {
                valid_at = t;
            }
        }
        assert!((3.0..4.1).contains(&valid_at), "{valid_at}");
        assert!((clock.map(10.0).unwrap() - (10.0 + FLOOR)).abs() < 1e-9);
    }

    #[test]
    fn tracks_a_50_ppm_rate_error() {
        let mut clock = ClockSync::default();
        let worst = run(
            &mut clock,
            60.0,
            0.002,
            |t| 3.0 + (t - 1000.0) * (1.0 - 50e-6),
            |t, rng| t + FLOOR + rng.jitter(5e-4),
            |_| FLOOR,
            10.0,
        );
        assert!(worst < 5e-5, "{worst}");
        let stats = clock.stats();
        assert!((stats.rate_ppm - 50.0).abs() < 2.0, "{stats:?}");
        assert!(stats.residual >= -1e-9);
    }

    #[test]
    fn tracks_ursim_running_4_percent_slow() {
        let mut clock = ClockSync::default();
        let worst = run(
            &mut clock,
            60.0,
            0.002,
            |t| (t - 1000.0) * 0.96,
            |t, rng| t + FLOOR + rng.jitter(1e-3),
            |_| FLOOR,
            10.0,
        );
        assert!(worst < 2e-4, "{worst}");
        let expected = (1.0 / 0.96 - 1.0) * 1e6;
        assert!((clock.stats().rate_ppm - expected).abs() < 20.0, "{:?}", clock.stats());
    }

    #[test]
    fn batched_reads_map_to_the_sample_time() {
        // 500 Hz samples read every 10.37 ms: receive_time lags by up to a
        // whole batch, the mapped time does not.
        let read = 0.010_37;
        let mut clock = ClockSync::default();
        let worst = run(
            &mut clock,
            60.0,
            0.002,
            |t| t - 1000.0,
            |t, rng| {
                let arrive = t + FLOOR + rng.jitter(2e-4);
                libm::ceil(arrive / read) * read
            },
            |_| FLOOR,
            10.0,
        );
        assert!(worst < 2e-4, "{worst}");
    }

    #[test]
    fn reseeds_after_controller_clock_jumps() {
        for jump in [1.0, -5.0] {
            let mut clock = ClockSync::default();
            let worst = run(
                &mut clock,
                60.0,
                0.002,
                |t| {
                    let hw = (t - 1000.0) * (1.0 - 50e-6);
                    if t >= 1020.0 { hw + jump } else { hw }
                },
                |t, rng| t + FLOOR + rng.jitter(5e-4),
                |_| FLOOR,
                30.0,
            );
            assert!(worst < 5e-5, "jump {jump}: {worst}");
            assert_eq!(clock.stats().reseeds, 1, "jump {jump}");
        }
    }

    #[test]
    fn reseeds_after_a_sustained_delay_step() {
        let mut clock = ClockSync::default();
        let step = |t: f64| if t >= 1020.0 { FLOOR + 0.05 } else { FLOOR };
        let worst = run(
            &mut clock,
            60.0,
            0.002,
            |t| t - 1000.0,
            |t, rng| t + step(t) + rng.jitter(5e-4),
            step,
            30.0,
        );
        assert!(worst < 5e-5, "{worst}");
        assert_eq!(clock.stats().reseeds, 1);
    }

    #[test]
    fn stamps_a_state_buffer() {
        let mut clock = ClockSync::default();
        let mut buf = [f64::NAN; CoreState::LEN];
        let mut state = CoreState::UNKNOWN;
        state.hw_timestamp = 1.0;
        state.receive_time = 50.0;
        state.cmd_timestamp_echo = 49.996;
        state.write_to(&mut buf).unwrap();
        let stamp = clock.stamp_state(&mut buf).unwrap();
        let state = CoreState::read_from(&buf).unwrap();
        assert_eq!((state.timestamp, state.timestamp_source), (stamp.time, stamp.source));
        assert_eq!(state.timestamp, 50.0);
        assert!((clock.stats().min_round_trip - 0.004).abs() < 1e-9);
        assert!(clock.stamp_state(&mut buf[..10]).is_err());
    }
}
