//! The controller's own kinematics, read from the primary interface (port
//! 30001): the robot-state packet's KinematicsInfo (the calibrated DH table)
//! and ConfigurationData (robot type). The driver compares them with an
//! variant and any installed calibration at connect; `tools/fetch_ur_model.py`
//! in this repository reads the same packet to save an arm's model.

use std::io::Read as _;
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// The controller's standard-DH table and identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControllerKinematics {
    pub a: [f64; 6],
    pub alpha: [f64; 6],
    pub d: [f64; 6],
    pub theta: [f64; 6],
    /// `robot_type` and `robot_subtype` of ConfigurationData, when seen.
    pub robot_type: Option<(i32, i32)>,
}

const ROBOT_STATE: u8 = 16;
const KINEMATICS_INFO: u8 = 5;
const CONFIGURATION_DATA: u8 = 6;

fn f64s<const N: usize>(b: &[u8]) -> [f64; N] {
    core::array::from_fn(|i| {
        let mut x = [0u8; 8];
        x.copy_from_slice(&b[8 * i..8 * i + 8]);
        f64::from_be_bytes(x)
    })
}

fn i32_at(b: &[u8], at: usize) -> i32 {
    i32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Parse the sub-packages of one robot-state packet body (after the 5-byte
/// header) into `out`. Returns whether KinematicsInfo was found.
pub fn parse_robot_state(body: &[u8], out: &mut ControllerKinematics) -> bool {
    let mut found = false;
    let mut at = 0;
    while at + 5 <= body.len() {
        let len = i32_at(body, at) as usize;
        if len < 5 || at + len > body.len() {
            break;
        }
        let sub = &body[at + 5..at + len];
        match body[at + 4] {
            // 6 u32 checksums, then theta, a, d, alpha
            KINEMATICS_INFO if sub.len() >= 24 + 24 * 8 => {
                let v: [f64; 24] = f64s(&sub[24..]);
                out.theta.copy_from_slice(&v[0..6]);
                out.a.copy_from_slice(&v[6..12]);
                out.d.copy_from_slice(&v[12..18]);
                out.alpha.copy_from_slice(&v[18..24]);
                found = true;
            }
            // limits (12 + 12 doubles), 5 doubles, DH a/d/alpha/theta
            // (24 doubles), masterboard, controller box, type, subtype
            CONFIGURATION_DATA if sub.len() >= 53 * 8 + 16 => {
                let i = 53 * 8;
                out.robot_type = Some((i32_at(sub, i + 8), i32_at(sub, i + 12)));
            }
            _ => {}
        }
        at += len;
    }
    found
}

/// Read the controller's kinematics from `host`'s primary interface.
pub fn read_kinematics(host: &str, timeout: Duration) -> std::io::Result<ControllerKinematics> {
    let addr = super::resolve(host, 30001)?;
    let mut s = TcpStream::connect_timeout(&addr, timeout)?;
    s.set_read_timeout(Some(Duration::from_millis(100)))?;
    let deadline = Instant::now() + timeout;
    let mut out = ControllerKinematics {
        a: [0.0; 6],
        alpha: [0.0; 6],
        d: [0.0; 6],
        theta: [0.0; 6],
        robot_type: None,
    };
    let mut buf = std::vec::Vec::new();
    let mut chunk = [0u8; 65536];
    let mut found = false;
    while Instant::now() < deadline {
        match s.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(e) => return Err(e),
        }
        while buf.len() >= 5 {
            let len = i32_at(&buf, 0) as usize;
            if len < 5 {
                return Err(std::io::Error::other("bad primary-interface packet"));
            }
            if buf.len() < len {
                break;
            }
            if buf[4] == ROBOT_STATE {
                found |= parse_robot_state(&buf[5..len], &mut out);
            }
            buf.drain(..len);
        }
        if found && out.robot_type.is_some() {
            return Ok(out);
        }
    }
    if found {
        Ok(out)
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "no KinematicsInfo from the primary interface",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sub(kind: u8, payload: &[u8]) -> std::vec::Vec<u8> {
        let mut v = ((payload.len() + 5) as i32).to_be_bytes().to_vec();
        v.push(kind);
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn parses_kinematics_and_type() {
        let mut kin = std::vec![0xFFu8; 24];
        for k in 0..24 {
            kin.extend_from_slice(&(k as f64).to_be_bytes());
        }
        kin.extend_from_slice(&0u32.to_be_bytes());
        let mut cfg = std::vec![0u8; 53 * 8];
        for v in [1i32, 2, 3, 4] {
            cfg.extend_from_slice(&v.to_be_bytes());
        }
        let mut body = sub(0, &[0u8; 10]);
        body.extend(sub(KINEMATICS_INFO, &kin));
        body.extend(sub(CONFIGURATION_DATA, &cfg));
        let mut out = ControllerKinematics {
            a: [0.0; 6],
            alpha: [0.0; 6],
            d: [0.0; 6],
            theta: [0.0; 6],
            robot_type: None,
        };
        assert!(parse_robot_state(&body, &mut out));
        assert_eq!(out.theta, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(out.a[0], 6.0);
        assert_eq!(out.d[0], 12.0);
        assert_eq!(out.alpha[5], 23.0);
        assert_eq!(out.robot_type, Some((3, 4)));
    }
}
