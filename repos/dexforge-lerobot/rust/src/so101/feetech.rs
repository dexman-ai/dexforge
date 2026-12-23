//! Wire protocol of the Feetech STS3215 servos (`no_std`, allocation-free): packets, registers and
//! the number formats in them. No I/O; `bus.rs` moves the bytes.
//!
//! A packet is `FF FF id length instruction-or-error params.. checksum`, 16-bit values little-endian.
//! Register addresses and encodings are those LeRobot drives the same servos with.

/// Servos on the bus: the five joints (ids 1..=5), then the jaw (id 6).
pub const SERVOS: usize = 6;
/// Index of the jaw among the servos.
pub const JAW: usize = 5;
/// `Model_Number` of an STS3215.
pub const MODEL_STS3215: u16 = 777;
/// Largest register block one servo returns here.
pub const MAX_BLOCK: usize = 16;

/// Register addresses.
pub mod reg {
    pub const MODEL_NUMBER: u8 = 3;
    /// Minimum then maximum position limit, 2 bytes each.
    pub const POSITION_LIMITS: u8 = 9;
    pub const MAX_TORQUE_LIMIT: u8 = 16;
    pub const PHASE: u8 = 18;
    pub const PROTECTION_CURRENT: u8 = 28;
    /// Homing offset (2 bytes); the operating mode is at +2.
    pub const HOMING_OFFSET: u8 = 31;
    pub const OVERLOAD_TORQUE: u8 = 36;
    pub const TORQUE_ENABLE: u8 = 40;
    /// Acceleration (1); goal position, goal time, goal velocity and torque limit (2 each) follow.
    pub const ACCELERATION: u8 = 41;
    pub const GOAL_POSITION: u8 = 42;
    /// Start of the state block ([`super::StateBlock`]).
    pub const PRESENT_POSITION: u8 = 56;
}

/// Length of the state block: `Present_Position` (56) through `Present_Current` (69, 70).
pub const STATE_LEN: usize = 15;

const SYNC_READ: u8 = 0x82;
const SYNC_WRITE: u8 = 0x83;
const BROADCAST: u8 = 0xFE;

/// Bytes on the wire for one state reply of every servo.
pub const STATE_REPLY_BYTES: usize = SERVOS * (6 + STATE_LEN);

fn checksum(bytes: &[u8]) -> u8 {
    !bytes.iter().fold(0u8, |s, b| s.wrapping_add(*b))
}

/// Outgoing packets, sent with one write.
#[derive(Clone, Copy, Debug)]
pub struct Outgoing {
    buf: [u8; Self::CAPACITY],
    len: usize,
}

impl Default for Outgoing {
    fn default() -> Self {
        Self::new()
    }
}

impl Outgoing {
    /// Room for a joint write, a jaw write and a state request.
    const CAPACITY: usize = 128;

    pub const fn new() -> Self {
        Outgoing {
            buf: [0; Self::CAPACITY],
            len: 0,
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    fn push(&mut self, bytes: &[u8]) {
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
    }

    /// Finish the packet that starts at `start` (its length and checksum).
    fn finish(&mut self, start: usize) {
        self.buf[start + 3] = (self.len - start - 3) as u8;
        let sum = checksum(&self.buf[start + 2..self.len]);
        self.push(&[sum]);
    }

    /// Ask every servo for `len` bytes from `addr`; each answers in turn.
    pub fn sync_read(&mut self, addr: u8, len: u8) -> &mut Self {
        let start = self.len;
        self.push(&[0xFF, 0xFF, BROADCAST, 0, SYNC_READ, addr, len]);
        for i in 0..SERVOS {
            self.push(&[i as u8 + 1]);
        }
        self.finish(start);
        self
    }

    /// Write `N` bytes from `addr` to consecutive servos starting at index `first`. Unacknowledged.
    pub fn sync_write<const N: usize>(
        &mut self,
        addr: u8,
        first: usize,
        rows: &[[u8; N]],
    ) -> &mut Self {
        let start = self.len;
        self.push(&[0xFF, 0xFF, BROADCAST, 0, SYNC_WRITE, addr, N as u8]);
        for (i, row) in rows.iter().enumerate() {
            self.push(&[(first + i) as u8 + 1]);
            self.push(row);
        }
        self.finish(start);
        self
    }
}

/// One valid packet found in the received bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame<'a> {
    pub id: u8,
    pub params: &'a [u8],
}

/// Find the first valid packet in `rx`. Returns how many bytes are used up (junk included) and the
/// packet; `None` means more bytes are needed.
pub fn next_frame(rx: &[u8]) -> (usize, Option<Frame<'_>>) {
    let mut at = 0;
    while at < rx.len() {
        let rest = &rx[at..];
        let header = rest[0] == 0xFF && rest.get(1).is_none_or(|b| *b == 0xFF);
        // An id is never FF: a third FF means the packet starts one byte later.
        if !header || rest.get(2) == Some(&0xFF) {
            at += 1;
            continue;
        }
        let Some(&length) = rest.get(3) else { break };
        let end = 4 + length as usize;
        if !(2..=MAX_BLOCK + 2).contains(&(length as usize)) {
            at += 1;
            continue;
        }
        if rest.len() < end {
            break;
        }
        if checksum(&rest[2..end - 1]) != rest[end - 1] {
            at += 1;
            continue;
        }
        let frame = Frame {
            id: rest[2],
            params: &rest[5..end - 1],
        };
        return (at + end, Some(frame));
    }
    (at, None)
}

/// Decode sign-magnitude with the sign in bit `sign`.
pub fn signed(raw: u16, sign: u32) -> i32 {
    let magnitude = (raw & ((1 << sign) - 1)) as i32;
    if raw & (1 << sign) != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// 16-bit little-endian value at `at`.
pub fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

/// One servo's state block, decoded.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StateBlock {
    /// Ticks.
    pub position: i32,
    /// Ticks per second.
    pub velocity: i32,
    /// Motor duty, -1..1 (not a torque).
    pub load: f64,
    /// Degrees Celsius.
    pub temperature: f64,
    /// Fault bits: 0 voltage, 1 angle sensor, 2 overheat, 3 over-current, 5 overload.
    pub status: u8,
    /// Ampere.
    pub current: f64,
}

impl StateBlock {
    /// Ampere per count of `Present_Current`.
    const CURRENT_UNIT: f64 = 0.0065;

    pub fn decode(b: &[u8; MAX_BLOCK]) -> StateBlock {
        StateBlock {
            position: signed(u16_at(b, 0), 15),
            velocity: signed(u16_at(b, 2), 15),
            load: signed(u16_at(b, 4), 10) as f64 / 1000.0,
            temperature: b[7] as f64,
            status: b[9],
            current: signed(u16_at(b, 13), 15) as f64 * Self::CURRENT_UNIT,
        }
    }
}

/// One servo's calibration, as `lerobot-calibrate` stores it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServoCalibration {
    /// Offset the servo itself applies (its `Homing_Offset` register).
    pub homing_offset: i32,
    /// Measured travel (ticks), also the servo's position limits.
    pub range_min: i32,
    pub range_max: i32,
}

/// Radians per tick, with LeRobot's 4095 ticks per turn (its `DEGREES` normalisation).
pub const RAD_PER_TICK: f64 = 2.0 * core::f64::consts::PI / 4095.0;

impl ServoCalibration {
    /// Ticks -> rad: zero is the middle of the measured travel.
    pub fn to_rad(&self, ticks: i32) -> f64 {
        (ticks as f64 - 0.5 * (self.range_min + self.range_max) as f64) * RAD_PER_TICK
    }

    /// Rad -> ticks, clamped to the measured travel.
    pub fn to_ticks(&self, q: f64) -> i32 {
        let t = q / RAD_PER_TICK + 0.5 * (self.range_min + self.range_max) as f64;
        (libm::round(t) as i32).clamp(self.range_min, self.range_max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets_match_the_documented_bytes() {
        // Sync read of 2 bytes at 56 from ids 1..=6: sum(FE 0A 82 38 02 01..06) = 0x1D9 -> !D9 = 26.
        let mut o = Outgoing::new();
        o.sync_read(reg::PRESENT_POSITION, 2);
        assert_eq!(
            o.bytes(),
            [0xFF, 0xFF, 0xFE, 0x0A, 0x82, 0x38, 0x02, 1, 2, 3, 4, 5, 6, 0x26]
        );
        let mut o = Outgoing::new();
        o.sync_write(reg::TORQUE_ENABLE, JAW, &[[1u8]]);
        assert_eq!(
            o.bytes(),
            [0xFF, 0xFF, 0xFE, 0x06, 0x83, 0x28, 0x01, 6, 1, !0xB7u8]
        );
    }

    #[test]
    fn frames_survive_junk_splits_and_bad_checksums() {
        let good = [0xFF, 0xFF, 0x01, 0x04, 0x00, 0x18, 0x05, !0x22u8];
        assert_eq!(next_frame(&good[..5]), (0, None));
        let f = Frame {
            id: 1,
            params: &[0x18, 0x05],
        };
        assert_eq!(next_frame(&good), (8, Some(f)));
        // Leading junk, including an extra FF.
        let junk = [
            0x00, 0xFF, 0xFF, 0xFF, 0x01, 0x04, 0x00, 0x18, 0x05, !0x22u8,
        ];
        assert_eq!(next_frame(&junk), (10, Some(f)));
        // A corrupt packet is skipped, the next one found.
        let mut two = [0u8; 16];
        two[..8].copy_from_slice(&good);
        two[8..].copy_from_slice(&good);
        two[5] ^= 1;
        assert_eq!(next_frame(&two), (16, Some(f)));
    }

    #[test]
    fn sign_magnitude() {
        assert_eq!(signed(5, 15), 5);
        assert_eq!(signed(0x8005, 15), -5);
        assert_eq!(signed(0x0C00 | 0x01, 11), -1025);
    }

    #[test]
    fn angles_match_lerobot_degrees() {
        // LeRobot: deg = (ticks - mid) * 360 / 4095. shoulder_pan of a real calibration: mid 2095.
        let c = ServoCalibration {
            homing_offset: 0,
            range_min: 734,
            range_max: 3456,
        };
        assert_eq!(c.to_rad(2095), 0.0);
        let deg = c.to_rad(1913).to_degrees();
        assert!((deg - (1913.0 - 2095.0) * 360.0 / 4095.0).abs() < 1e-9);
        for t in [734, 1000, 2095, 3456] {
            assert_eq!(c.to_ticks(c.to_rad(t)), t);
        }
        assert_eq!(c.to_ticks(10.0), 3456); // clamped to the travel
    }
}
