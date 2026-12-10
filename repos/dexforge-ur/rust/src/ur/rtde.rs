//! Minimal RTDE client (protocol v2) for the driver (WI-24).
//!
//! One TCP connection to port 30004. The output recipe is decoded by a reader
//! thread into a flat `f64` sample (every RTDE type fits: INT32 / UINT32 /
//! UINT8 / BOOL exactly, UINT64 exactly for the bits used); the latest sample
//! is kept with its sequence number, and the number of samples overwritten
//! before anyone read them is counted. The input recipe is written by the
//! caller's thread from a flat `f64` slice in recipe order.

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::string::{String, ToString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use std::vec::Vec;

use dexhal::math::HostClock;

pub const PORT: u16 = 30004;
const PROTOCOL_VERSION: u16 = 2;

mod pkt {
    pub const REQUEST_PROTOCOL_VERSION: u8 = b'V';
    pub const TEXT_MESSAGE: u8 = b'M';
    pub const DATA_PACKAGE: u8 = b'U';
    pub const SETUP_OUTPUTS: u8 = b'O';
    pub const SETUP_INPUTS: u8 = b'I';
    pub const START: u8 = b'S';
    pub const PAUSE: u8 = b'P';
}

/// RTDE field type of a recipe entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldType {
    Bool,
    Uint8,
    Uint32,
    Uint64,
    Int32,
    Double,
    Vector3d,
    Vector6d,
    Vector6Int32,
    Vector6Uint32,
}

impl FieldType {
    fn parse(s: &str) -> Option<FieldType> {
        Some(match s {
            "BOOL" => FieldType::Bool,
            "UINT8" => FieldType::Uint8,
            "UINT32" => FieldType::Uint32,
            "UINT64" => FieldType::Uint64,
            "INT32" => FieldType::Int32,
            "DOUBLE" => FieldType::Double,
            "VECTOR3D" => FieldType::Vector3d,
            "VECTOR6D" => FieldType::Vector6d,
            "VECTOR6INT32" => FieldType::Vector6Int32,
            "VECTOR6UINT32" => FieldType::Vector6Uint32,
            _ => return None,
        })
    }

    /// Number of `f64` slots.
    pub fn slots(self) -> usize {
        match self {
            FieldType::Vector3d => 3,
            FieldType::Vector6d | FieldType::Vector6Int32 | FieldType::Vector6Uint32 => 6,
            _ => 1,
        }
    }

    fn element_bytes(self) -> usize {
        match self {
            FieldType::Bool | FieldType::Uint8 => 1,
            FieldType::Uint32
            | FieldType::Int32
            | FieldType::Vector6Int32
            | FieldType::Vector6Uint32 => 4,
            _ => 8,
        }
    }

    fn decode(self, b: &[u8]) -> f64 {
        match self {
            FieldType::Bool | FieldType::Uint8 => b[0] as f64,
            FieldType::Uint32 | FieldType::Vector6Uint32 => {
                u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f64
            }
            FieldType::Int32 | FieldType::Vector6Int32 => {
                i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f64
            }
            FieldType::Uint64 => u64::from_be_bytes(b[..8].try_into().unwrap_or([0; 8])) as f64,
            _ => f64::from_be_bytes(b[..8].try_into().unwrap_or([0; 8])),
        }
    }

    fn encode(self, v: f64, out: &mut Vec<u8>) {
        match self {
            FieldType::Bool | FieldType::Uint8 => out.push(v.clamp(0.0, 255.0) as u8),
            FieldType::Uint32 | FieldType::Vector6Uint32 => {
                out.extend_from_slice(&(v.max(0.0) as u32).to_be_bytes())
            }
            FieldType::Int32 | FieldType::Vector6Int32 => {
                out.extend_from_slice(&(v as i32).to_be_bytes())
            }
            FieldType::Uint64 => out.extend_from_slice(&(v.max(0.0) as u64).to_be_bytes()),
            _ => out.extend_from_slice(&v.to_be_bytes()),
        }
    }
}

/// A negotiated recipe: field names, types and the `f64` offset of each.
#[derive(Clone, Debug)]
pub struct Recipe {
    pub id: u8,
    pub names: Vec<String>,
    pub types: Vec<FieldType>,
    pub offsets: Vec<usize>,
    pub slots: usize,
}

impl Recipe {
    fn new(id: u8, names: &[&str], types: Vec<FieldType>) -> Recipe {
        let mut offsets = Vec::with_capacity(types.len());
        let mut slots = 0;
        for t in &types {
            offsets.push(slots);
            slots += t.slots();
        }
        Recipe {
            id,
            names: names.iter().map(|s| s.to_string()).collect(),
            types,
            offsets,
            slots,
        }
    }

    /// Offset of `name` in the flat sample.
    pub fn offset(&self, name: &str) -> Option<usize> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| self.offsets[i])
    }
}

/// RTDE errors (static descriptions, as `ArmError::Fault` needs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RtdeError {
    Io(String),
    Protocol(&'static str),
    /// A recipe field the controller does not know.
    NotFound(String),
    /// An input field another RTDE client already owns.
    InUse(String),
}

impl From<std::io::Error> for RtdeError {
    fn from(e: std::io::Error) -> Self {
        RtdeError::Io(e.to_string())
    }
}

fn write_packet(s: &mut TcpStream, kind: u8, body: &[u8]) -> Result<(), RtdeError> {
    let len = u16::try_from(body.len() + 3).map_err(|_| RtdeError::Protocol("packet too large"))?;
    let mut buf = Vec::with_capacity(body.len() + 3);
    buf.extend_from_slice(&len.to_be_bytes());
    buf.push(kind);
    buf.extend_from_slice(body);
    s.write_all(&buf)?;
    Ok(())
}

fn read_packet(s: &mut TcpStream, body: &mut Vec<u8>) -> Result<u8, RtdeError> {
    let mut head = [0u8; 3];
    s.read_exact(&mut head)?;
    let len = u16::from_be_bytes([head[0], head[1]]) as usize;
    if len < 3 {
        return Err(RtdeError::Protocol("short RTDE packet"));
    }
    body.resize(len - 3, 0);
    s.read_exact(body)?;
    Ok(head[2])
}

/// Read until a packet of `kind` arrives (text messages are skipped).
fn expect(s: &mut TcpStream, kind: u8) -> Result<Vec<u8>, RtdeError> {
    let mut body = Vec::new();
    loop {
        let k = read_packet(s, &mut body)?;
        if k == kind {
            return Ok(body);
        }
        if k != pkt::TEXT_MESSAGE && k != pkt::DATA_PACKAGE {
            return Err(RtdeError::Protocol("unexpected RTDE reply"));
        }
    }
}

fn setup(s: &mut TcpStream, kind: u8, prefix: &[u8], names: &[&str]) -> Result<Recipe, RtdeError> {
    let mut body = prefix.to_vec();
    body.extend_from_slice(names.join(",").as_bytes());
    write_packet(s, kind, &body)?;
    let reply = expect(s, kind)?;
    let (&id, types) = reply
        .split_first()
        .ok_or(RtdeError::Protocol("empty recipe reply"))?;
    let types = core::str::from_utf8(types)
        .map_err(|_| RtdeError::Protocol("recipe types are not UTF-8"))?;
    let mut parsed = Vec::with_capacity(names.len());
    for (name, t) in names.iter().zip(types.split(',')) {
        match t {
            "NOT_FOUND" => return Err(RtdeError::NotFound(name.to_string())),
            "IN_USE" => return Err(RtdeError::InUse(name.to_string())),
            _ => parsed.push(FieldType::parse(t).ok_or(RtdeError::Protocol("unknown RTDE type"))?),
        }
    }
    if parsed.len() != names.len() || id == 0 {
        return Err(RtdeError::Protocol("recipe rejected"));
    }
    Ok(Recipe::new(id, names, parsed))
}

/// Latest output sample and link statistics.
#[derive(Debug)]
pub struct Latest {
    pub data: Vec<f64>,
    /// Incremented on every sample.
    pub seq: u64,
    /// [`HostClock`] time at which the sample's packet arrived (`NAN`
    /// before the first sample).
    pub received_at: f64,
    /// Samples overwritten before [`Rtde::take_latest`] saw them.
    pub skipped: u64,
    unread: bool,
    pub error: Option<String>,
}

struct Shared {
    latest: Mutex<Latest>,
    cond: Condvar,
    stop: AtomicBool,
}

/// A started RTDE session.
pub struct Rtde {
    stream: TcpStream,
    pub output: Recipe,
    pub input: Recipe,
    shared: Arc<Shared>,
    reader: Option<JoinHandle<()>>,
    buf: Vec<u8>,
}

impl Rtde {
    /// Connect, negotiate v2, set up both recipes and start streaming. Each
    /// output packet is stamped with `clock` as soon as it is read.
    pub fn start(
        host: &str,
        frequency_hz: f64,
        outputs: &[&str],
        inputs: &[&str],
        timeout: Duration,
        clock: HostClock,
    ) -> Result<Rtde, RtdeError> {
        let addr = super::resolve(host, PORT)?;
        let mut s = TcpStream::connect_timeout(&addr, timeout)?;
        s.set_nodelay(true)?;
        s.set_read_timeout(Some(timeout))?;
        s.set_write_timeout(Some(timeout))?;

        write_packet(
            &mut s,
            pkt::REQUEST_PROTOCOL_VERSION,
            &PROTOCOL_VERSION.to_be_bytes(),
        )?;
        if expect(&mut s, pkt::REQUEST_PROTOCOL_VERSION)?.first() != Some(&1) {
            return Err(RtdeError::Protocol("controller refused RTDE protocol v2"));
        }
        let output = setup(
            &mut s,
            pkt::SETUP_OUTPUTS,
            &frequency_hz.to_be_bytes(),
            outputs,
        )?;
        let input = setup(&mut s, pkt::SETUP_INPUTS, &[], inputs)?;
        write_packet(&mut s, pkt::START, &[])?;
        if expect(&mut s, pkt::START)?.first() != Some(&1) {
            return Err(RtdeError::Protocol("controller refused to start RTDE"));
        }

        let shared = Arc::new(Shared {
            latest: Mutex::new(Latest {
                data: std::vec![f64::NAN; output.slots],
                seq: 0,
                received_at: f64::NAN,
                skipped: 0,
                unread: false,
                error: None,
            }),
            cond: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let rs = s.try_clone()?;
        // Blocking: `shutdown` unblocks the reader. A dead controller shows
        // up as a stale sample in `read_state`.
        rs.set_read_timeout(None)?;
        let recipe = output.clone();
        let sh = shared.clone();
        let reader = std::thread::Builder::new()
            .name("ur-rtde-reader".into())
            .spawn(move || reader_loop(rs, recipe, sh, clock))
            .map_err(|e| RtdeError::Io(e.to_string()))?;

        Ok(Rtde {
            stream: s,
            output,
            input,
            shared,
            reader: Some(reader),
            buf: Vec::with_capacity(512),
        })
    }

    /// Copy the latest sample into `out` (resized) and mark it read; returns
    /// its sequence number, host receive time and the skipped-sample count.
    pub fn take_latest(&self, out: &mut Vec<f64>) -> Result<(u64, f64, u64), RtdeError> {
        let mut l = self
            .shared
            .latest
            .lock()
            .map_err(|_| RtdeError::Protocol("RTDE reader panicked"))?;
        if let Some(e) = &l.error {
            return Err(RtdeError::Io(e.clone()));
        }
        out.clear();
        out.extend_from_slice(&l.data);
        l.unread = false;
        Ok((l.seq, l.received_at, l.skipped))
    }

    /// Block until a sample newer than `seq` arrives (or the timeout).
    pub fn wait_newer(&self, seq: u64, timeout: Duration) -> Result<u64, RtdeError> {
        let deadline = Instant::now() + timeout;
        let mut l = self
            .shared
            .latest
            .lock()
            .map_err(|_| RtdeError::Protocol("RTDE reader panicked"))?;
        while l.seq <= seq {
            if let Some(e) = &l.error {
                return Err(RtdeError::Io(e.clone()));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(RtdeError::Protocol("no RTDE sample within the timeout"));
            }
            l = self
                .shared
                .cond
                .wait_timeout(l, deadline - now)
                .map_err(|_| RtdeError::Protocol("RTDE reader panicked"))?
                .0;
        }
        Ok(l.seq)
    }

    /// Send one input packet; `values` is the flat input recipe.
    pub fn send(&mut self, values: &[f64]) -> Result<(), RtdeError> {
        if values.len() < self.input.slots {
            return Err(RtdeError::Protocol("input values shorter than the recipe"));
        }
        self.buf.clear();
        self.buf
            .extend_from_slice(&[0, 0, pkt::DATA_PACKAGE, self.input.id]);
        for (t, &off) in self.input.types.iter().zip(&self.input.offsets) {
            for k in 0..t.slots() {
                t.encode(values[off + k], &mut self.buf);
            }
        }
        let len = self.buf.len() as u16;
        self.buf[..2].copy_from_slice(&len.to_be_bytes());
        self.stream.write_all(&self.buf)?;
        Ok(())
    }

    /// Pause streaming and close the connection.
    pub fn close(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        let _ = write_packet(&mut self.stream, pkt::PAUSE, &[]);
        let _ = self.stream.shutdown(Shutdown::Both);
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Rtde {
    fn drop(&mut self) {
        if self.reader.is_some() {
            self.shutdown();
        }
    }
}

fn reader_loop(mut s: TcpStream, recipe: Recipe, shared: Arc<Shared>, clock: HostClock) {
    let mut body = Vec::with_capacity(1024);
    let mut sample = std::vec![0.0; recipe.slots];
    while !shared.stop.load(Ordering::Relaxed) {
        let read = read_packet(&mut s, &mut body);
        let received_at = clock();
        let kind = match read {
            Ok(k) => k,
            Err(e) => {
                if !shared.stop.load(Ordering::Relaxed) {
                    if let Ok(mut l) = shared.latest.lock() {
                        l.error = Some(std::format!("{e:?}"));
                    }
                    shared.cond.notify_all();
                }
                return;
            }
        };
        if kind != pkt::DATA_PACKAGE || body.first() != Some(&recipe.id) {
            continue;
        }
        let mut pos = 1;
        let mut ok = true;
        for (t, &off) in recipe.types.iter().zip(&recipe.offsets) {
            let eb = t.element_bytes();
            for k in 0..t.slots() {
                if pos + eb > body.len() {
                    ok = false;
                    break;
                }
                sample[off + k] = t.decode(&body[pos..pos + eb]);
                pos += eb;
            }
        }
        if !ok {
            continue;
        }
        if let Ok(mut l) = shared.latest.lock() {
            l.data.copy_from_slice(&sample);
            l.seq += 1;
            l.received_at = received_at;
            if l.unread {
                l.skipped += 1;
            }
            l.unread = true;
        }
        shared.cond.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_offsets_and_codec() {
        let r = Recipe::new(
            1,
            &["a", "b", "c"],
            std::vec![FieldType::Double, FieldType::Vector6d, FieldType::Int32],
        );
        assert_eq!(r.offsets, [0, 1, 7]);
        assert_eq!(r.slots, 8);
        assert_eq!(r.offset("c"), Some(7));
        let mut b = Vec::new();
        FieldType::Int32.encode(-5.0, &mut b);
        FieldType::Uint8.encode(200.0, &mut b);
        FieldType::Double.encode(1.5, &mut b);
        assert_eq!(FieldType::Int32.decode(&b[0..4]), -5.0);
        assert_eq!(FieldType::Uint8.decode(&b[4..5]), 200.0);
        assert_eq!(FieldType::Double.decode(&b[5..13]), 1.5);
        assert_eq!(
            FieldType::Int32.decode(&2147483647i32.to_be_bytes()),
            2147483647.0
        );
    }
}
