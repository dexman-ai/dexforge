//! Shared readers and checks for the per-arm reference datasets.
//!
//! Not a crate on its own: each OEM crate includes this file once from its
//! `src/lib.rs` as `#[cfg(test)] #[path = ...] mod datasets;`, as it does with
//! `ik_path.rs` and `perf/arm_timing.rs`. The arm's tests pass the dataset in
//! with `include_bytes!`, so the only per-arm inputs are the arm type, its DOF
//! and the blob.
//!
//! * `test_data.bin` — `ssik` IK reference poses and solutions (`DXIK` format,
//!   written by `codegen/ik_test_data.py`): [`ssik_version`], [`ik_cases`].
//! * `dynamics_test_data.bin` — Pinocchio ground truth (written by
//!   `codegen/generate_dynamics_test_data.py`): [`check_dynamics`].

#![allow(dead_code)]

extern crate std;

use std::vec::Vec;

use dexhal::math::ArmModel;

fn read_u32(bytes: &[u8], offset: &mut usize) -> u32 {
    let v = u32::from_le_bytes(bytes[*offset..*offset + 4].try_into().unwrap());
    *offset += 4;
    v
}

fn read_f64(bytes: &[u8], offset: &mut usize) -> f64 {
    let v = f64::from_le_bytes(bytes[*offset..*offset + 8].try_into().unwrap());
    *offset += 8;
    v
}

fn read_array<const N: usize>(bytes: &[u8], offset: &mut usize) -> [f64; N] {
    core::array::from_fn(|_| read_f64(bytes, offset))
}

// --- IK reference data (`test_data.bin`) ------------------------------------

/// Byte offset just past the `ssik_version` string of a `DXIK` v1 blob.
fn ik_header(raw: &[u8]) -> (usize, usize) {
    assert!(
        raw.len() >= 12 && &raw[0..4] == b"DXIK",
        "invalid test_data.bin header"
    );
    let mut offset = 4;
    assert_eq!(
        read_u32(raw, &mut offset),
        1,
        "unsupported test_data.bin format version"
    );
    let ver_len = read_u32(raw, &mut offset) as usize;
    (offset, offset + ver_len)
}

/// The `ssik` version recorded in a `test_data.bin` blob.
pub fn ssik_version(raw: &'static [u8]) -> &'static str {
    let (start, end) = ik_header(raw);
    core::str::from_utf8(&raw[start..end]).expect("invalid UTF-8 ssik_version in test_data.bin")
}

/// Every case of a `test_data.bin` blob as `(row-major target pose,
/// reference solutions, singular)`.
pub fn ik_cases<const N: usize>(raw: &[u8]) -> Vec<([f64; 16], Vec<[f64; N]>, bool)> {
    let (_, mut offset) = ik_header(raw);
    let dof = read_u32(raw, &mut offset) as usize;
    let n_cases = read_u32(raw, &mut offset) as usize;
    let _allow_refinement = read_u32(raw, &mut offset);
    let _refinement_max_iters = read_u32(raw, &mut offset);
    assert_eq!(dof, N, "test_data.bin DOF mismatch");
    assert!(n_cases > 0, "test_data.bin has no cases");

    let mut out = Vec::with_capacity(n_cases);
    for _ in 0..n_cases {
        let _q_fk: [f64; N] = read_array(raw, &mut offset);
        let tf = read_array::<16>(raw, &mut offset);
        let singular = read_u32(raw, &mut offset) != 0;
        let n_sols = read_u32(raw, &mut offset) as usize;
        let solutions = (0..n_sols)
            .map(|_| read_array::<N>(raw, &mut offset))
            .collect();
        out.push((tf, solutions, singular));
    }
    assert_eq!(offset, raw.len(), "test_data.bin length mismatch");
    out
}

// --- Dynamics ground truth (`dynamics_test_data.bin`) -----------------------

/// Absolute torque / inertia tolerance. The generated code and Pinocchio
/// agree to about 1e-13 when both come from the same URDF, and a URDF edit as
/// small as rounding `pi/2` to eight digits shows up at 1e-8 or more. A
/// failure here most often means `generated_dynamics.rs` or the dataset was
/// not regenerated after the URDF changed.
pub const DYNAMICS_ATOL: f64 = 1e-9;

/// Gravity the datasets are generated with unless `--gravity` says otherwise.
pub const DEFAULT_GRAVITY: [f64; 3] = [0.0, 0.0, -9.81];

/// One Pinocchio sample. On disk, per case, little-endian `f64`:
/// `q[N]`, `qd[N]`, `qdd[N]`, `gravity_torque[N]`, `mass_matrix[N*N]`
/// (row-major), `coriolis_torque[N]`, `inverse_dynamics_torque[N]`.
struct DynamicsCase<const N: usize> {
    q: [f64; N],
    qd: [f64; N],
    qdd: [f64; N],
    gravity_torque: [f64; N],
    mass_matrix: [[f64; N]; N],
    coriolis_torque: [f64; N],
    inverse_dynamics_torque: [f64; N],
}

fn dynamics_cases<const N: usize>(raw: &[u8]) -> Vec<DynamicsCase<N>> {
    let case_bytes = (6 * N + N * N) * 8;
    assert!(
        !raw.is_empty() && raw.len() % case_bytes == 0,
        "dynamics_test_data.bin is {} bytes, not a whole number of {N}-DOF cases",
        raw.len()
    );
    let mut offset = 0;
    let mut out = Vec::with_capacity(raw.len() / case_bytes);
    while offset < raw.len() {
        out.push(DynamicsCase {
            q: read_array(raw, &mut offset),
            qd: read_array(raw, &mut offset),
            qdd: read_array(raw, &mut offset),
            gravity_torque: read_array(raw, &mut offset),
            mass_matrix: core::array::from_fn(|_| read_array(raw, &mut offset)),
            coriolis_torque: read_array(raw, &mut offset),
            inverse_dynamics_torque: read_array(raw, &mut offset),
        });
    }
    out
}

fn max_abs_diff<'a>(
    a: impl IntoIterator<Item = &'a f64>,
    b: impl IntoIterator<Item = &'a f64>,
) -> f64 {
    a.into_iter().zip(b).fold(0.0, |m, (x, y)| {
        let d = libm::fabs(x - y);
        assert!(d.is_finite(), "non-finite dynamics comparison");
        m.max(d)
    })
}

/// Pinocchio parity of `A`'s dynamics.
///
/// `gravity` must be the vector the dataset was generated with (the
/// generator's `--gravity`, [`DEFAULT_GRAVITY`] by default). Checks, for every
/// case, that `flange_gravity`, `flange_mass_matrix`, `flange_coriolis` and
/// `flange_inverse_dynamics` match the reference within [`DYNAMICS_ATOL`], and
/// that `inverse_dynamics = M qdd + C + g`.
///
/// Before treating a mismatch as a dynamics bug, confirm the joint order of
/// the dataset (the generator prints it; it is the URDF actuated order) and
/// the gravity vector.
pub fn check_dynamics<A: ArmModel<N, MAX>, const N: usize, const MAX: usize>(
    raw: &[u8],
    gravity: &[f64; 3],
) {
    assert!(A::HAS_DYNAMICS, "{} has no dynamics", A::NAME);
    assert!(gravity.iter().all(|g| g.is_finite()), "non-finite gravity");
    let name = A::NAME;
    let mut worst = [0.0f64; 4];
    for (idx, c) in dynamics_cases::<N>(raw).iter().enumerate() {
        let g = A::flange_gravity(&c.q, gravity);
        let m = A::flange_mass_matrix(&c.q);
        let cor = A::flange_coriolis(&c.q, &c.qd);
        let tau = A::flange_inverse_dynamics(&c.q, &c.qd, &c.qdd, gravity);

        let dg = max_abs_diff(&g, &c.gravity_torque);
        let dm = max_abs_diff(m.iter().flatten(), c.mass_matrix.iter().flatten());
        let dc = max_abs_diff(&cor, &c.coriolis_torque);
        let dtau = max_abs_diff(&tau, &c.inverse_dynamics_torque);
        for (w, d) in worst.iter_mut().zip([dg, dm, dc, dtau]) {
            *w = w.max(d);
        }
        assert!(
            dg < DYNAMICS_ATOL,
            "{name} case {idx}: gravity max|Δ|={dg:e}\n got={g:?}\n ref={:?}",
            c.gravity_torque
        );
        assert!(
            dm < DYNAMICS_ATOL,
            "{name} case {idx}: mass_matrix max|Δ|={dm:e}"
        );
        assert!(
            dc < DYNAMICS_ATOL,
            "{name} case {idx}: coriolis max|Δ|={dc:e}\n got={cor:?}\n ref={:?}",
            c.coriolis_torque
        );
        assert!(
            dtau < DYNAMICS_ATOL,
            "{name} case {idx}: inverse_dynamics max|Δ|={dtau:e}\n got={tau:?}\n ref={:?}",
            c.inverse_dynamics_torque
        );

        let composed: [f64; N] = core::array::from_fn(|i| {
            (0..N).map(|j| m[i][j] * c.qdd[j]).sum::<f64>() + cor[i] + g[i]
        });
        let d = max_abs_diff(&tau, &composed);
        assert!(
            d < DYNAMICS_ATOL,
            "{name} case {idx}: τ ≠ M qdd + C qd + g (max|Δ|={d:e})"
        );
    }
    assert!(
        worst.iter().all(|&d| d < DYNAMICS_ATOL),
        "{name} worst Δ: g={:e}, M={:e}, C={:e}, τ={:e}",
        worst[0],
        worst[1],
        worst[2],
        worst[3]
    );
}
