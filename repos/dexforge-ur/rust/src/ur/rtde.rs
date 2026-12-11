//! Minimal RTDE client (protocol v2) for the driver (WI-24).
//!
//! One TCP connection to port 30004, and no threads: the OS receive buffer
//! (sized to [`RCVBUF_BYTES`] before connecting) is the sample queue, and
//! [`Rtde::recv`] decodes the next output packet from it on the caller's
//! thread, non-blocking or up to a deadline, into a flat `f64` sample (every
//! RTDE type fits: INT32 / UINT32 / UINT8 / BOOL exactly, UINT64 exactly for
//! the bits used). Nothing is overwritten: every packet is decoded in order.
//! The input recipe is written from a flat `f64` slice in recipe order.
//!
//! Once streaming, the socket stays non-blocking and waits go through
//! [`dexforge_ur_io::wait`] (`poll` / `WSAPoll`). A receive timeout
//! (`SO_RCVTIMEO`) is not used: on Windows, after a timed-out receive the
//! stack can hold arriving data for a timer tick (~16 ms) and release it as
//! one burst.

use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::string::{String, ToString};
use std::time::{Duration, Instant};
use std::vec::Vec;

use dexforge_ur_io::Ready;
use dexhal::math::HostClock;

pub const PORT: u16 = 30004;
const PROTOCOL_VERSION: u16 = 2;

/// Requested socket receive buffer: seconds of 500 Hz output at the recipe's
/// size (Windows' 64 KB default holds ~100 ms). Best effort; the OS may cap it.
pub const RCVBUF_BYTES: usize = 4 << 20;

/// Bytes read from the socket per call.
const RX_CHUNK: usize = 64 << 10;

/// Longest wait for send-buffer space for one input packet.
const SEND_TIMEOUT: Duration = Duration::from_secs(1);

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

/// A started RTDE session.
pub struct Rtde {
    stream: TcpStream,
    pub output: Recipe,
    pub input: Recipe,
    clock: HostClock,
    /// Received bytes; `rx[rx_pos..]` is not yet decoded.
    rx: Vec<u8>,
    rx_pos: usize,
    /// [`HostClock`] time of the socket read that delivered the newest bytes.
    rx_time: f64,
    tx: Vec<u8>,
    open: bool,
}

impl Rtde {
    /// Connect, negotiate v2, set up both recipes and start streaming.
    /// Packets are stamped with `clock` when the read that completes them
    /// returns.
    pub fn start(
        host: &str,
        frequency_hz: f64,
        outputs: &[&str],
        inputs: &[&str],
        timeout: Duration,
        clock: HostClock,
    ) -> Result<Rtde, RtdeError> {
        let addr = super::resolve(host, PORT)?;
        let sock = socket2::Socket::new(
            socket2::Domain::for_address(addr),
            socket2::Type::STREAM,
            Some(socket2::Protocol::TCP),
        )?;
        // Before connecting, so the TCP window scale can use it.
        let _ = sock.set_recv_buffer_size(RCVBUF_BYTES);
        sock.connect_timeout(&addr.into(), timeout)?;
        let mut s: TcpStream = sock.into();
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
        s.set_nonblocking(true)?;

        Ok(Rtde {
            stream: s,
            output,
            input,
            clock,
            // A full chunk always fits after compaction (< one packet left).
            rx: Vec::with_capacity(RX_CHUNK + usize::from(u16::MAX)),
            rx_pos: 0,
            rx_time: f64::NAN,
            tx: Vec::with_capacity(512),
            open: true,
        })
    }

    /// Decode the next output packet into `out` (the output recipe's
    /// `slots`) and return its receive time, oldest packet first. With
    /// `deadline` `None` this never blocks; otherwise it blocks until a packet
    /// is complete or `deadline` passes. `Ok(None)`: no packet.
    pub fn recv(
        &mut self,
        out: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<Option<f64>, RtdeError> {
        if out.len() < self.output.slots {
            return Err(RtdeError::Protocol("output buffer shorter than the recipe"));
        }
        loop {
            if self.decode(out) {
                return Ok(Some(self.rx_time));
            }
            let wait = match deadline {
                None => None,
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return Ok(None);
                    }
                    Some(d - now)
                }
            };
            if !self.fill(wait)? && deadline.is_none() {
                return Ok(None);
            }
        }
    }

    /// Decode the next complete data package of the output recipe, skipping
    /// other packets; `false` when no complete one is buffered.
    fn decode(&mut self, out: &mut [f64]) -> bool {
        let recipe = &self.output;
        loop {
            let pending = &self.rx[self.rx_pos..];
            if pending.len() < 3 {
                break;
            }
            let len = usize::from(u16::from_be_bytes([pending[0], pending[1]])).max(3);
            if pending.len() < len {
                break;
            }
            let kind = pending[2];
            let body = &pending[3..len];
            self.rx_pos += len;
            if kind != pkt::DATA_PACKAGE || body.first() != Some(&recipe.id) {
                continue;
            }
            let mut pos = 1;
            let mut ok = true;
            'fields: for (t, &off) in recipe.types.iter().zip(&recipe.offsets) {
                let eb = t.element_bytes();
                for k in 0..t.slots() {
                    if pos + eb > body.len() {
                        ok = false;
                        break 'fields;
                    }
                    out[off + k] = t.decode(&body[pos..pos + eb]);
                    pos += eb;
                }
            }
            if ok {
                return true;
            }
        }
        if self.rx_pos > 0 {
            self.rx.drain(..self.rx_pos);
            self.rx_pos = 0;
        }
        false
    }

    /// One socket read, waiting up to `wait` for data when none is pending;
    /// `false` when nothing arrived.
    fn fill(&mut self, wait: Option<Duration>) -> Result<bool, RtdeError> {
        if !self.open {
            return Err(RtdeError::Io("RTDE connection closed".into()));
        }
        if self.read_once()? {
            return Ok(true);
        }
        match wait {
            Some(t) if dexforge_ur_io::wait(&self.stream, Ready::Read, t)? => self.read_once(),
            _ => Ok(false),
        }
    }

    /// One non-blocking socket read; `false` when nothing was pending.
    fn read_once(&mut self) -> Result<bool, RtdeError> {
        let old = self.rx.len();
        self.rx.resize(old + RX_CHUNK, 0);
        let read = self.stream.read(&mut self.rx[old..]);
        let now = (self.clock)();
        let n = match read {
            Ok(0) => {
                self.rx.truncate(old);
                self.open = false;
                return Err(RtdeError::Io("RTDE connection closed".into()));
            }
            Ok(n) => n,
            Err(e) => {
                self.rx.truncate(old);
                return match e.kind() {
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted => {
                        Ok(false)
                    }
                    _ => {
                        self.open = false;
                        Err(e.into())
                    }
                };
            }
        };
        self.rx.truncate(old + n);
        self.rx_time = now;
        Ok(true)
    }

    /// Send one input packet; `values` is the flat input recipe.
    pub fn send(&mut self, values: &[f64]) -> Result<(), RtdeError> {
        if values.len() < self.input.slots {
            return Err(RtdeError::Protocol("input values shorter than the recipe"));
        }
        self.tx.clear();
        self.tx
            .extend_from_slice(&[0, 0, pkt::DATA_PACKAGE, self.input.id]);
        for (t, &off) in self.input.types.iter().zip(&self.input.offsets) {
            for k in 0..t.slots() {
                t.encode(values[off + k], &mut self.tx);
            }
        }
        let len = self.tx.len() as u16;
        self.tx[..2].copy_from_slice(&len.to_be_bytes());
        // The socket takes a small packet whole unless the send buffer is
        // full; then wait for space, up to SEND_TIMEOUT.
        let deadline = Instant::now() + SEND_TIMEOUT;
        let mut sent = 0;
        while sent < self.tx.len() {
            match self.stream.write(&self.tx[sent..]) {
                Ok(0) => return Err(RtdeError::Io("RTDE connection closed".into())),
                Ok(n) => sent += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    let now = Instant::now();
                    if now >= deadline
                        || !dexforge_ur_io::wait(&self.stream, Ready::Write, deadline - now)?
                    {
                        return Err(RtdeError::Io("RTDE send timed out".into()));
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    /// Pause streaming and close the connection.
    pub fn close(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        if !self.open {
            return;
        }
        self.open = false;
        let _ = self.stream.set_nonblocking(false);
        let _ = self
            .stream
            .set_write_timeout(Some(Duration::from_millis(200)));
        let _ = write_packet(&mut self.stream, pkt::PAUSE, &[]);
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

impl Drop for Rtde {
    fn drop(&mut self) {
        self.shutdown();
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

    extern "C" fn zero() -> f64 {
        0.0
    }

    fn packet(kind: u8, body: &[u8]) -> Vec<u8> {
        let mut v = ((body.len() + 3) as u16).to_be_bytes().to_vec();
        v.push(kind);
        v.extend_from_slice(body);
        v
    }

    fn data(id: u8, t: f64, x: i32) -> Vec<u8> {
        let mut body = std::vec![id];
        body.extend_from_slice(&t.to_be_bytes());
        body.extend_from_slice(&x.to_be_bytes());
        packet(pkt::DATA_PACKAGE, &body)
    }

    /// Packets are decoded in order without a thread: batched, split across
    /// reads, other recipes and text skipped, deadlines honoured.
    #[test]
    fn recv_decodes_in_order_without_a_thread() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        client.set_nonblocking(true).unwrap();
        let output = Recipe::new(
            2,
            &["timestamp", "x"],
            std::vec![FieldType::Double, FieldType::Int32],
        );
        let mut rtde = Rtde {
            stream: client,
            output,
            input: Recipe::new(3, &[], Vec::new()),
            clock: zero,
            rx: Vec::new(),
            rx_pos: 0,
            rx_time: f64::NAN,
            tx: Vec::new(),
            open: true,
        };
        let mut out = [0.0; 2];
        let soon = || Some(Instant::now() + Duration::from_millis(500));

        let mut wire = data(2, 1.0, 10);
        wire.extend(packet(pkt::TEXT_MESSAGE, b"hello"));
        wire.extend(data(9, 9.0, 99));
        wire.extend(data(2, 2.0, 20));
        let third = data(2, 3.0, 30);
        wire.extend_from_slice(&third[..5]);
        server.write_all(&wire).unwrap();

        assert_eq!(rtde.recv(&mut out, soon()).unwrap(), Some(0.0));
        assert_eq!(out, [1.0, 10.0]);
        assert!(rtde.recv(&mut out, None).unwrap().is_some());
        assert_eq!(out, [2.0, 20.0]);
        assert_eq!(rtde.recv(&mut out, None).unwrap(), None, "partial packet");
        assert_eq!(
            rtde.recv(&mut out, Some(Instant::now() + Duration::from_millis(20)))
                .unwrap(),
            None,
            "deadline"
        );
        server.write_all(&third[5..]).unwrap();
        assert!(rtde.recv(&mut out, soon()).unwrap().is_some());
        assert_eq!(out, [3.0, 30.0]);

        drop(server);
        assert!(rtde.recv(&mut out, soon()).is_err(), "closed");
    }
}
