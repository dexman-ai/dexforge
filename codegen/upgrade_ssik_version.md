# Upgrading the Locked `ssik` Version

## Overview

This runbook describes how to upgrade the locked `ssik` version in [`pyproject.toml`](../pyproject.toml). The `ssik` library (`personalrobotics/ssik`) is the source of truth for analytical inverse kinematics solvers; dexforge translates those solvers into `#![no_std]` Rust inside each OEM driver crate (`repos/dexforge-<oem>/rust/src/drivers/<arm>/`) backed by shared numerical kernels in [`dexhal/src/math/`](../dexhal/src/math).

When upgrading `ssik`:
1. **Prepare** an isolated environment with the target `ssik` version and update `pyproject.toml`.
2. **Inspect** changes in `ssik` since the previously locked version.
3. **Analyze and update** the shared math kernels in `dexhal/src/math/` if solver algorithms or tolerances changed.
4. **Diff** each arm's generated `<arm>_ik.py` artifact and retranslate `ik_solver.rs` (or refresh `arm.rs` / dynamics) if the artifact changed.
5. **Regenerate** baked solver constants (`consts.rs` / `pq.rs`) and `ssik` IK reference datasets (`test_data.bin`, `test_data.rs`) for every arm.
6. **Verify** with `ik_test_data.py --check`, `cargo test` across `dexhal` and all OEM crates, and `pytest codegen/tests -v`.

---

## Step 1: Preparation

### 1.1 Read the current locked version
```bash
grep 'ssik==' pyproject.toml
```
This shows the currently pinned version (e.g., `"ssik==1.2.3",`).

### 1.2 Update `pyproject.toml` and install the target `ssik` version
Update `"ssik==<NEW_VERSION>"` under `[project].dependencies` in `pyproject.toml` so `codegen/ssik_artifact.py` and `codegen/ik_test_data.py` (which enforce that the installed `ssik.__version__` matches `pyproject.toml`) accept the newly installed version, then install into a clean virtual environment:
```bash
python -m venv /tmp/ssik-upgrade
source /tmp/ssik-upgrade/bin/activate
pip install .
```

---

## Step 2: Inspect `ssik` Changes

### 2.1 Review the changelog / commit range
```bash
git clone https://github.com/personalrobotics/ssik.git /tmp/ssik-repo
cd /tmp/ssik-repo
git log --oneline <OLD_TAG>..<NEW_TAG>
```

### 2.2 Check core solver, kinematics, and test modules
Inspect changes under:
- `ssik/solvers/` — Subproblem solvers (`sp6_runtime`), Raghavan-Roth elimination, joint-lock schedules.
- `ssik/kinematics/` — Product-of-exponentials chain extraction, chain reversal, LM refinement, and residual calculation.
- `ssik/core/tolerances.py` — Default numerical and deduplication tolerances.
- `ssik/prebuilt/` — Prebuilt artifacts (reflects solver codegen changes).
- `tests/` (specifically `test_prebuilt_sanity.py`, `test_prebuilt_uniform_fuzz.py`, `_hypothesis_strategies.py`, and per-solver contract tests) — Check for any modified assertions, tolerance ceilings, singularity filters, or newly added common prebuilt tests so they can be mirrored in our Rust test suites (`codegen/templates/arm/arm.rs.tmpl` and per-arm `ik_solver.rs`).

---

## Step 3: Analyze Impact on `dexhal::math` Kernels

### 3.1 Map `ssik` modules to `dexhal/src/math/`

| Python (`ssik`) | Rust (`dexhal::math`) | File |
| :--- | :--- | :--- |
| `ssik.solvers.sp6_runtime` (`solve`, subproblems, polynomial roots) | `ssik_core::{sp1_solve, sp3_solve, sp4_solve, sp5_solve, sp6_solve, quartic_roots, cubic_roots, rr_real_roots, wrap_to_pi}` | `dexhal/src/math/ssik_core.rs` |
| `ssik.kinematics` (FK, pose residuals, Levenberg-Marquardt refinement) | `kinematics::{Transform, lm_refine, lm_refine6, mat4_frob_diff, norm12}` | `dexhal/src/math/kinematics.rs` |
| Post-processing (joint limits, modulo-$2\pi$ dedup, seed ordering) | `postprocess::*` | `dexhal/src/math/postprocess.rs` |
| `ssik.core.tolerances.TolerancePolicy` | `tolerances::TolerancePolicy` | `dexhal/src/math/tolerances.rs` |

### 3.2 Update and test `dexhal` if needed
- If a subproblem algorithm, root finder, or tolerance default changed in `ssik`, update the corresponding module in `dexhal/src/math/` while keeping `#![no_std]`, `#![forbid(unsafe_code)]`, zero heap allocation, and bounded loop ceilings.
- Run the `dexhal` test suite:
  ```bash
  cargo test --manifest-path dexhal/Cargo.toml
  ```

---

## Step 4: Analyze Impact on Arm Drivers

### 4.1 Rebuild and diff `<arm>_ik.py` artifacts
For each arm in the repository, rebuild its artifact from its committed URDF and compare against the provenance artifact (or `ssik.prebuilt.<arm>_ik` if `codegen/<arm>_ik.py` is not yet committed):

```bash
D=repos/dexforge-ur/rust/src/drivers/ur5
python codegen/ssik_artifact.py build --urdf $D/ur5.urdf --base base_link --ee ee_link \
    --out /tmp/upgrade/ur5_ik.py
diff -u $D/codegen/ur5_ik.py /tmp/upgrade/ur5_ik.py
```

If `codegen/<arm>_ik.py` is not present in a legacy driver directory, compare against `ssik.prebuilt`:
```bash
python -c "import inspect, ssik.prebuilt.ur5_ik as m; print(inspect.getsource(m), end='')" > /tmp/upgrade/ur5_prebuilt.py
diff -u /tmp/upgrade/ur5_prebuilt.py /tmp/upgrade/ur5_ik.py
```

Repeat for all committed arms (`ur5`, `franka_panda`, `xarm7`, `piper`, `rizon4`, `rizon10`, `z1`). You can inspect any artifact's `BASE_LINK`, `EE_LINK`, and solver family with:
```bash
python codegen/ssik_artifact.py inspect /tmp/upgrade/<arm>_ik.py --arm <arm>
```

### 4.2 Act on artifact diffs
- **No change or comment/metadata-only change:** Copy the updated `<arm>_ik.py` to `drivers/<arm>/codegen/<arm>_ik.py` and proceed to Step 5.
- **Chain constant or joint limit change (`_JOINT_AXES`, `_JOINT_T_LEFTS`, `_JOINT_T_RIGHTS`, `_JOINT_LIMITS`):**
  1. Copy `<arm>_ik.py` to `drivers/<arm>/codegen/<arm>_ik.py`.
  2. Regenerate `arm.rs` (`python codegen/scaffold.py --oem <oem> --arm <arm> --urdf $D/<arm>.urdf --base <base> --ee <ee> --only arm.rs`).
  3. Recompile symbolic kinematics/dynamics (`python codegen/generate_dynamics.py --artifact $D/codegen/<arm>_ik.py --urdf $D/<arm>.urdf --base <base> --ee <ee> --arm <arm> --output $D/generated_dynamics.rs`).
- **Solver algorithm or algebraic block change:**
  - Retranslate `ik_solver.rs` with a coding agent following [`codegen/new_driver.md`](new_driver.md) (Steps 3–4) and [`codegen/translate_ssik_artifact.md`](translate_ssik_artifact.md).
  - UR arms have no generator, so Step 5.1 will not pick up their changes. Re-port any `_solve_algebraic` change in `ur5_ik.py` / `ur3e_ik.py` by hand into the shared `repos/dexforge-ur/rust/src/drivers/ur_common.rs` and the arms' `MODEL` constants, re-snapping rounding residue (see that file's module docs).
- **Upstream `ssik` test suite changes (`tests/test_prebuilt_*.py`, `_hypothesis_strategies.py`):**
  - If `ssik` modified its shared prebuilt sanity/fuzz tests (e.g., non-singular `q*` sampling filters, `tight_policy` + `allow_refinement` checks, or FK residual ceilings) or added new common prebuilt contract tests, port those changes into [`codegen/templates/arm/arm.rs.tmpl`](templates/arm/arm.rs.tmpl) (see `flange_all_closes_on_fk_targets` and `ssik_non_singular_roundtrip_and_tight_policy_suite`) and per-arm `ik_solver.rs` test modules, then regenerate `arm.rs` across all arms (`python codegen/scaffold.py ... --only arm.rs`).

---

## Step 5: Regenerate Baked Constants and IK Test Data

### 5.1 Regenerate baked constants (`consts.rs` / `pq.rs`)
For arms in categories 2–4 (general-6R and 7-DOF joint-lock):
```bash
python repos/dexforge-franka/rust/src/drivers/franka_panda/codegen/generate_code.py
python repos/dexforge-ufactory/rust/src/drivers/xarm7/codegen/generate_code.py
python repos/dexforge-agilex/rust/src/drivers/piper/codegen/generate_code.py
python repos/dexforge-flexiv/rust/src/drivers/rizon_codegen/generate_code.py        # all Rizon arms
```

### 5.2 Regenerate `ssik` IK reference datasets (`test_data.bin` & `test_data.rs`)
Every arm's `test_data.bin` records the `ssik` version header and is checked against `pyproject.toml`:
```bash
python repos/dexforge-ur/rust/src/drivers/ur5/codegen/generate_test_data.py
python repos/dexforge-franka/rust/src/drivers/franka_panda/codegen/generate_test_data.py
python repos/dexforge-ufactory/rust/src/drivers/xarm7/codegen/generate_test_data.py
python repos/dexforge-agilex/rust/src/drivers/piper/codegen/generate_test_data.py
python repos/dexforge-flexiv/rust/src/drivers/rizon_codegen/generate_test_data.py   # all Rizon arms
python repos/dexforge-unitree/rust/src/drivers/z1/codegen/generate_test_data.py
```

### 5.3 Verify dataset version consistency
```bash
python codegen/ik_test_data.py --check
```
This confirms every arm's `test_data.bin` carries the version in `pyproject.toml` and a non-empty case list.

---

## Step 6: Run Tests

### 6.1 Run Rust tests (`dexhal` + OEM driver crates)
```bash
cargo test --manifest-path dexhal/Cargo.toml
for toml in repos/dexforge-*/Cargo.toml; do
    cargo test --manifest-path "$toml"
done
```

### 6.2 Run `codegen` unit tests
```bash
pytest codegen/tests -v
```

---

## Troubleshooting

- **`RuntimeError: Installed ssik version (...) does not match pyproject.toml (...)`**
  Ensure `pyproject.toml` was updated to `"ssik==<NEW_VERSION>"` before running `ssik_artifact.py`, `generate_test_data.py`, or `ik_test_data.py --check`.
- **IK reference tests fail after regenerating `test_data.bin`**
  Do not loosen test tolerances (`1e-5` FK closure / strict joint match, `1e-3` singular joint dedup). Diff the old and new `<arm>_ik.py` artifacts to identify which subproblem, lock-sample schedule, or algebraic coefficient changed, and update `ik_solver.rs` (or `dexhal/src/math/`) to match.
- **Crate fails `#![no_std]` or embedded target check**
  Verify no `std` imports or heap allocations (`Vec`, `Box`) were introduced outside `#[cfg(test)]`:
  ```bash
  cargo build --manifest-path dexhal/Cargo.toml --release --target thumbv7em-none-eabihf
  ```

---

## Checklist

- [ ] Updated `pyproject.toml` to `"ssik==<NEW_VERSION>"`
- [ ] Reviewed `ssik` changelog and diffed solver/kinematics modules
- [ ] Diffed upstream `ssik` shared prebuilt tests (`test_prebuilt_sanity.py`, `test_prebuilt_uniform_fuzz.py`, `_hypothesis_strategies.py`) and ported any updated/new common tests into `codegen/templates/arm/arm.rs.tmpl` (and regenerated `arm.rs`)
- [ ] Updated `dexhal/src/math/` kernels if needed (`cargo test --manifest-path dexhal/Cargo.toml` passes)
- [ ] Diffed `<arm>_ik.py` for each arm and updated `ik_solver.rs` / `arm.rs` / `generated_dynamics.rs` if needed
- [ ] Regenerated `consts.rs` / `pq.rs` where applicable (`generate_code.py`)
- [ ] Regenerated `test_data.bin` and `test_data.rs` for all arms (`generate_test_data.py`)
- [ ] `python codegen/ik_test_data.py --check` passes
- [ ] `cargo test` passes for `dexhal` and all `repos/dexforge-*` crates
- [ ] `pytest codegen/tests -v` passes
