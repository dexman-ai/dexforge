//! The servo bus: serial I/O, one exchange at a time.
//!
//! The bus is half duplex and the servos only answer when asked. A state sample is therefore a
//! request plus six replies (about 1.5 ms at 1 Mbaud), and nothing else may be sent until they are
//! in. [`Bus::poll`] collects them without blocking, so a request sent right after a command is
//! answered by the time the kernel's next cycle reads.

use std::boxed::Box;
use std::io::{self, Read, Write};
use std::time::Duration;

use dexhal::math::{ArmError, HostClock};

use super::feetech::{
    next_frame, Outgoing, StateBlock, MAX_BLOCK, SERVOS, STATE_LEN, STATE_REPLY_BYTES,
};

const BAUD: u32 = 1_000_000;
/// Seconds after which a missing reply is lost (USB adapters can hold data for ~16 ms).
const REPLY_TIMEOUT: f64 = 0.03;
/// Attempts of a register read during `connect`.
const READ_ATTEMPTS: usize = 3;
/// Consecutive lost samples after which the link is reported lost.
pub const MAX_LOST: u32 = 5;

const IO_FAILED: ArmError = ArmError::Fault("so101: serial I/O failed (unplugged?)");

/// Byte transport of the bus. The tests put simulated servos behind it.
pub trait Port: Send {
    fn send(&mut self, bytes: &[u8]) -> io::Result<()>;
    /// Bytes received within `timeout`, or 0.
    fn receive(&mut self, buf: &mut [u8], timeout: Duration) -> io::Result<usize>;
    fn discard_input(&mut self) -> io::Result<()>;
}

struct Serial(Box<dyn serialport::SerialPort>);

impl Port for Serial {
    fn send(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.0.write_all(bytes)
    }

    fn receive(&mut self, buf: &mut [u8], timeout: Duration) -> io::Result<usize> {
        if timeout.is_zero() && self.0.bytes_to_read()? == 0 {
            return Ok(0);
        }
        self.0.set_timeout(timeout.max(Duration::from_millis(1)))?;
        match self.0.read(buf) {
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::TimedOut
                        | io::ErrorKind::WouldBlock
                        | io::ErrorKind::Interrupted
                ) =>
            {
                Ok(0)
            }
            r => r,
        }
    }

    fn discard_input(&mut self) -> io::Result<()> {
        Ok(self.0.clear(serialport::ClearBuffer::Input)?)
    }
}

/// Open the serial port of a servo bus.
pub fn open(path: &str) -> Result<Box<dyn Port>, ArmError> {
    let port = serialport::new(path, BAUD)
        .timeout(Duration::from_millis(20))
        .open()
        .map_err(|_| ArmError::Fault("so101: cannot open the serial port"))?;
    Ok(Box::new(Serial(port)))
}

type Blocks = [[u8; MAX_BLOCK]; SERVOS];

/// A request whose replies are not all in yet.
struct Exchange {
    /// Host time it was sent.
    sent: f64,
    /// Bytes each servo returns.
    len: usize,
    /// Bit per servo that has answered.
    got: u8,
    blocks: Blocks,
}

/// State of all servos at one time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub servos: [StateBlock; SERVOS],
    /// Host time the replies were on the wire. They can wait in the OS buffer until the next cycle,
    /// so this is worked out from the request, not taken when they are read.
    pub time: f64,
}

pub struct Bus {
    port: Box<dyn Port>,
    clock: HostClock,
    rx: [u8; 512],
    rx_len: usize,
    exchange: Option<Exchange>,
    /// A sample that has arrived but has not been read by the kernel.
    ready: Option<Sample>,
    /// Samples lost in a row, and since `connect`.
    lost_in_a_row: u32,
    lost_total: u64,
}

impl Bus {
    pub fn new(port: Box<dyn Port>, clock: HostClock) -> Result<Bus, ArmError> {
        let mut bus = Bus {
            port,
            clock,
            rx: [0; 512],
            rx_len: 0,
            exchange: None,
            ready: None,
            lost_in_a_row: 0,
            lost_total: 0,
        };
        bus.reset_input()?;
        Ok(bus)
    }

    fn reset_input(&mut self) -> Result<(), ArmError> {
        self.rx_len = 0;
        self.port.discard_input().map_err(|_| IO_FAILED)
    }

    pub fn now(&self) -> f64 {
        (self.clock)()
    }

    /// Samples in a row that got no complete answer.
    pub fn lost_in_a_row(&self) -> u32 {
        self.lost_in_a_row
    }

    /// Samples lost since `connect`.
    pub fn lost_total(&self) -> u64 {
        self.lost_total
    }

    pub fn is_idle(&self) -> bool {
        self.exchange.is_none() && self.ready.is_none()
    }

    pub fn take_sample(&mut self) -> Option<Sample> {
        self.ready.take()
    }

    fn begin(&mut self, len: usize) {
        self.exchange = Some(Exchange {
            sent: self.now(),
            len,
            got: 0,
            blocks: [[0; MAX_BLOCK]; SERVOS],
        });
    }

    /// Send packets that nobody answers. No exchange may be open.
    pub fn send(&mut self, out: &Outgoing) -> Result<(), ArmError> {
        self.port.send(out.bytes()).map_err(|_| IO_FAILED)
    }

    /// Send `out`, then ask for a state sample unless one is still waiting to be read.
    pub fn send_and_request(&mut self, out: &mut Outgoing) -> Result<(), ArmError> {
        let request = self.is_idle();
        if request {
            out.sync_read(super::feetech::reg::PRESENT_POSITION, STATE_LEN as u8);
        }
        self.send(out)?;
        if request {
            self.begin(STATE_LEN);
        }
        Ok(())
    }

    /// Take in what has arrived, waiting up to `wait` seconds for the first bytes.
    fn receive(&mut self, wait: f64) -> Result<(), ArmError> {
        let timeout = Duration::from_secs_f64(wait.clamp(0.0, REPLY_TIMEOUT));
        let n = self
            .port
            .receive(&mut self.rx[self.rx_len..], timeout)
            .map_err(|_| IO_FAILED)?;
        self.rx_len += n;
        let mut used = 0;
        loop {
            let (n, frame) = next_frame(&self.rx[used..self.rx_len]);
            used += n;
            let Some(frame) = frame else { break };
            let Some(x) = self.exchange.as_mut() else {
                continue;
            };
            let i = (frame.id as usize).wrapping_sub(1);
            if i < SERVOS && frame.params.len() == x.len {
                x.blocks[i][..x.len].copy_from_slice(frame.params);
                x.got |= 1 << i;
            }
        }
        self.rx.copy_within(used..self.rx_len, 0);
        self.rx_len -= used;
        if self.rx_len == self.rx.len() {
            self.rx_len = 0; // junk only
        }
        Ok(())
    }

    fn complete(&mut self) -> Option<Exchange> {
        let full = (1u8 << SERVOS) - 1;
        self.exchange.take_if(|x| x.got == full)
    }

    /// Whether the open exchange has timed out.
    fn expired(&self) -> bool {
        self.exchange
            .as_ref()
            .is_some_and(|x| self.now() - x.sent > REPLY_TIMEOUT)
    }

    /// Advance the open state exchange, waiting up to `wait` seconds for bytes. A completed sample
    /// is kept for [`take_sample`](Self::take_sample); a timed-out one is counted as lost.
    pub fn poll(&mut self, wait: f64) -> Result<(), ArmError> {
        if self.exchange.is_none() {
            return Ok(());
        }
        self.receive(wait)?;
        if let Some(x) = self.complete() {
            let on_wire = (STATE_REPLY_BYTES * 10) as f64 / BAUD as f64;
            let mut servos = [StateBlock::default(); SERVOS];
            for (s, b) in servos.iter_mut().zip(&x.blocks) {
                *s = StateBlock::decode(b);
            }
            self.ready = Some(Sample {
                servos,
                time: (x.sent + on_wire).min(self.now()),
            });
            self.lost_in_a_row = 0;
        } else if self.expired() {
            self.exchange = None;
            self.lost_in_a_row = self.lost_in_a_row.saturating_add(1);
            self.lost_total += 1;
            self.reset_input()?;
        }
        Ok(())
    }

    /// Finish the open exchange so the bus is free to write. Replies are normally in already; a
    /// missing one costs at most [`REPLY_TIMEOUT`].
    pub fn settle(&mut self) -> Result<(), ArmError> {
        while self.exchange.is_some() {
            self.poll(0.002)?;
        }
        Ok(())
    }

    /// Read `len` bytes from `addr` of every servo, blocking (`connect` only).
    pub fn read(&mut self, addr: u8, len: usize) -> Result<Blocks, ArmError> {
        self.settle()?;
        for _ in 0..READ_ATTEMPTS {
            let mut out = Outgoing::new();
            self.send(out.sync_read(addr, len as u8))?;
            self.begin(len);
            while !self.expired() {
                self.receive(0.002)?;
                if let Some(x) = self.complete() {
                    return Ok(x.blocks);
                }
            }
            self.exchange = None;
            self.reset_input()?;
        }
        Err(ArmError::Fault(
            "so101: a servo does not answer (power, cable, or another program using the port?)",
        ))
    }
}
