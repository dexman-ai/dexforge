//! Print the assembled controller program (`--gripper` for the Robotiq variant).
//! `cargo run --example ur_script > program.script`

fn main() {
    let gripper = std::env::args().any(|a| a == "--gripper");
    let params = dexforge_ur_core::ur::script::test_params(gripper);
    print!(
        "{}",
        dexforge_ur_core::ur::script::program(&params).expect("assemble")
    );
}
