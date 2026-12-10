//! Dashboard server client (port 29999, WI-25): line-based request / reply
//! with a timeout on every call.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::string::{String, ToString};
use std::time::{Duration, Instant};

pub const PORT: u16 = 29999;

/// `robotmode` values (RTDE `robot_mode` uses the same numbering).
pub mod robot_mode {
    pub const POWER_OFF: i32 = 3;
    pub const IDLE: i32 = 5;
    pub const RUNNING: i32 = 7;
}

/// RTDE `safety_mode` values.
pub mod safety_mode {
    pub const NORMAL: i32 = 1;
    pub const REDUCED: i32 = 2;
    pub const PROTECTIVE_STOP: i32 = 3;
    pub const RECOVERY: i32 = 4;
    pub const SAFEGUARD_STOP: i32 = 5;
    pub const SYSTEM_EMERGENCY_STOP: i32 = 6;
    pub const ROBOT_EMERGENCY_STOP: i32 = 7;
    pub const VIOLATION: i32 = 8;
    pub const FAULT: i32 = 9;
    pub const AUTOMATIC_MODE_SAFEGUARD_STOP: i32 = 12;
    pub const SYSTEM_THREE_POSITION_ENABLING_STOP: i32 = 13;
}

pub struct Dashboard {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
}

impl Dashboard {
    /// Connect and consume the welcome line.
    pub fn connect(host: &str, timeout: Duration) -> std::io::Result<Dashboard> {
        let addr = super::resolve(host, PORT)?;
        let s = TcpStream::connect_timeout(&addr, timeout)?;
        s.set_read_timeout(Some(timeout))?;
        s.set_write_timeout(Some(timeout))?;
        let mut d = Dashboard {
            reader: BufReader::new(s.try_clone()?),
            writer: s,
        };
        d.read_line()?;
        Ok(d)
    }

    fn read_line(&mut self) -> std::io::Result<String> {
        let mut line = String::new();
        if self.reader.read_line(&mut line)? == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "dashboard closed",
            ));
        }
        Ok(line.trim_end().to_string())
    }

    /// Send one command and return the reply line.
    pub fn call(&mut self, cmd: &str) -> std::io::Result<String> {
        self.writer.write_all(cmd.as_bytes())?;
        self.writer.write_all(b"\n")?;
        self.read_line()
    }

    /// `robotmode` as text, e.g. `RUNNING`.
    pub fn robot_mode(&mut self) -> std::io::Result<String> {
        let r = self.call("robotmode")?;
        Ok(r.rsplit(':').next().unwrap_or("").trim().to_string())
    }

    /// `is in remote control`; `None` on controllers without it (CB3, old
    /// PolyScope).
    pub fn remote_control(&mut self) -> std::io::Result<Option<bool>> {
        let r = self.call("is in remote control")?;
        Ok(match r.trim() {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        })
    }

    /// Power on, release the brakes, and wait until `robotmode` is RUNNING.
    pub fn power_up(&mut self, timeout: Duration) -> Result<(), &'static str> {
        let io = |_| "dashboard I/O failed";
        let deadline = Instant::now() + timeout;
        let mut released = false;
        loop {
            let mode = self.robot_mode().map_err(io)?;
            match mode.as_str() {
                "RUNNING" => return Ok(()),
                "POWER_OFF" => {
                    let r = self.call("power on").map_err(io)?;
                    if !r.to_ascii_lowercase().starts_with("powering on") {
                        return Err("dashboard refused `power on` (remote control off?)");
                    }
                }
                "IDLE" if !released => {
                    let r = self.call("brake release").map_err(io)?;
                    if !r.to_ascii_lowercase().starts_with("brake releasing") {
                        return Err("dashboard refused `brake release` (remote control off?)");
                    }
                    released = true;
                }
                "NO_CONTROLLER" | "DISCONNECTED" | "CONFIRM_SAFETY" | "BACKDRIVE" => {
                    return Err("robot is not in a state that can be powered on")
                }
                _ => {}
            }
            if Instant::now() >= deadline {
                return Err("timeout waiting for robotmode RUNNING");
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
}
