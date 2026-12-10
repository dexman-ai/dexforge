//! `connect` powers the arm on and releases the brakes; `disconnect` leaves
//! it powered and holding (spec C8). Real e-series controllers refuse
//! network power-on in local control, so neither does the driver; URSim
//! starts in local control (it doesn't enforce it). Enable the power-on
//! path in PolyScope (http://localhost:6080): Settings > System > Remote
//! Control > Enable, then select Remote Control in the header.

use super::*;
use dexforge_ur_core::ur::dashboard::Dashboard;

fn dashboard(host: &str) -> Dashboard {
    Dashboard::connect(host, Duration::from_secs(2)).expect("dashboard (29999)")
}

fn wait_mode(dash: &mut Dashboard, mode: &str, secs: f64) -> String {
    let t0 = Instant::now();
    loop {
        let m = dash.robot_mode().expect("dashboard robotmode");
        if m == mode || t0.elapsed().as_secs_f64() > secs {
            return m;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn power_off(dash: &mut Dashboard) {
    dash.call("power off").expect("power off");
    assert_eq!(wait_mode(dash, "POWER_OFF", 10.0), "POWER_OFF");
}

/// Leaves the arm powered for the other tests, pass or fail.
struct Repower(String);

impl Drop for Repower {
    fn drop(&mut self) {
        let _ = dashboard(&self.0).power_up(Duration::from_secs(30));
    }
}

#[test]
fn connect_powers_on_and_releases_brakes() {
    let _serial = serial();
    let host = host();
    let _repower = Repower(host.clone());
    let mut dash = dashboard(&host);

    // power_on=false: connect refuses an unpowered arm and leaves it off.
    power_off(&mut dash);
    let mut o = options(&host);
    o.power_on = false;
    let mut d = Ur5Driver::new(o, dexhal_plugin::perf_counter).unwrap();
    assert!(d.connect().is_err(), "power_on=false must not power up");
    assert_eq!(dash.robot_mode().unwrap(), "POWER_OFF");

    let mut d = Ur5Driver::new(options(&host), dexhal_plugin::perf_counter).unwrap();
    if dash.remote_control().unwrap() == Some(false) {
        let e = d.connect().expect_err("local control must refuse power-on");
        assert!(format!("{e:?}").contains("remote control"), "{e:?}");
        assert_eq!(dash.robot_mode().unwrap(), "POWER_OFF");
        println!(
            "controller is in local control: verified the refusal only; \
             enable Remote Control in PolyScope to test power-on"
        );
        return;
    }

    if let Err(e) = d.connect() {
        panic!("connect from POWER_OFF: {e:?}")
    }
    assert_eq!(
        dash.robot_mode().unwrap(),
        "RUNNING",
        "powered, brakes released"
    );
    let mut rig = Rig::new(d);
    let s = rig.idle(0.3);
    assert_eq!(s.fault_code, 0.0);
    assert!(s.q[..6].iter().all(|v| v.is_finite()));

    rig.d.disconnect().unwrap();
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(
        dash.robot_mode().unwrap(),
        "RUNNING",
        "disconnect keeps power"
    );
}
