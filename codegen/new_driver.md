# Master prompt — generate a dexhal OEM driver crate

You are a coding agent producing (or extending) the vendor crate
`repos/dexforge-<oem>/` for one arm `<arm>`. Work autonomously with your own
file and shell tools; run every command from the repository root. You are done
only when `cargo test --manifest-path repos/dexforge-<oem>/Cargo.toml` passes
and the arm's run-time plugin `plugins/<arm>` builds (Step 2, Step 4).

Read first: [`README.md`](README.md) (architecture and target layout),
[`dexhal/README.md`](../dexhal/README.md) (driver contract),
[`dexhal/mock/rust`](../dexhal/mock/rust) (reference `ArmDriver`).

## Inputs (from the user)

| Input | Use |
| :--- | :--- |
| `--oem`, `--arm` | Crate `repos/dexforge-<oem>`, module `drivers/<arm>` (snake_case). |
| URDF + `--base` / `--ee` links | Kinematic chain, limits, `<inertial>` data. |
| OEM data sheet / manifest values | `control_freq_hz`, `control_modes`, latency cycles, acceleration (and jerk) limits, sensing / native capabilities. |
| OEM hardware API / protocol spec | `ArmDriver::{connect, disconnect, read_states, write_command}` and optional native hooks. |

Ask for any missing input rather than inventing hardware facts. Never edit
`dexhal` and never copy its math into the vendor crate.

## Hard rules

- The crate depends on `dexhal` (path dependency), `libm` and `nalgebra`
  (`default-features = false`, `libm`). It never depends on `dexforge`.
- Everything under `drivers/<arm>/` is `#![no_std]`-compatible,
  `#![forbid(unsafe_code)]`, heap-free and bounded-iteration. Host I/O in
  `driver.rs` may use `std` only behind `#[cfg(feature = "std")]`.
- The driver crate keeps `#![forbid(unsafe_code)]`; never downgrade it to
  `deny` to make room for FFI. Vendor SDK and OS calls (sockets, `poll`,
  timers) go in a separate wrapper crate in the vendor repo (e.g.
  `repos/dexforge-<oem>/io` or `sdk`, a workspace member), which the driver
  crate depends on behind `feature = "std"`. That crate:
  - is the only place `unsafe` is allowed; it sets
    `#![deny(unsafe_op_in_unsafe_fn)]` and
    `#![warn(clippy::undocumented_unsafe_blocks)]`, and every `unsafe` block
    has a `// SAFETY:` comment;
  - exposes only safe functions (no `unsafe fn`, no raw pointers in its API),
    owns SDK handles and frees them in `Drop`, and returns `Result` for SDK
    status codes;
  - wraps every `extern "C"` callback in `catch_unwind` so no panic unwinds
    into the SDK, and hands callback-thread data to the driver through a
    bounded queue or a latest-value slot (the driver still reads on its own
    thread);
  - implements `Send` / `Sync` for SDK handles only when the SDK documents it;
  - for C++ SDKs, calls a small `extern "C"` shim built by `build.rs` (`cc`)
    or uses `cxx`. Raw bindings may live in a `-sys` crate beside it.
  Prefer declaring the few needed OS functions directly (as
  `dexhal_plugin`'s clock does) over adding an external crate for them.
- Use the shared kernels from `dexhal::math` (`ssik_core` subproblems,
  `kinematics`, `postprocess`, `tolerances`, LM refinement). Never reimplement
  subproblem solvers, root finders, refinement, joint wrapping or seed sorting.
- No finite-difference Jacobians anywhere in `ik_solver.rs` (refinement, DLS,
  or helpers). Use the arm's `generated_dynamics::jacobian` with
  `kinematics::residual_columns` and `lm_refine_masked_analytic` /
  `dls_ik`. See `translate_ssik_artifact.md` section 2.
- Do not hand-edit generated files: `arm.rs`, `generated_*.rs`, `test_data.*`,
  `dynamics_*`, `consts.rs` / `pq.rs`. Fix the generator inputs and rerun.
- The existing driver repos (`repos/dexforge-*`) predate dexhal and carry their
  own math copies; their `ik_solver.rs`, `generate_code.py`,
  `generate_test_data.py`, IK tests and dynamics tests are valid references for
  the *algorithm*, but rewrite their `crate::math::...` imports to `dexhal::math`.

## Step 1 — ssik artifact and family

```sh
python codegen/ik_test_data.py --check          # installed ssik == pyproject.toml
python codegen/ssik_artifact.py build --urdf <urdf> --base <base> --ee <ee> --out /tmp/<arm>_ik.py
python codegen/ssik_artifact.py inspect /tmp/<arm>_ik.py --arm <arm>
```

`inspect` reports `DOF`, `MAX_SOLUTIONS`, joint names/limits and the solver
family with its reference arm:

| Category | ssik solver | Reference | `MAX_SOLUTIONS` | Baked constants |
| :--- | :--- | :--- | :--- | :--- |
| 1 — closed-form 6R (`ikgeo` SP6) | `ikgeo.three_parallel`, `ikgeo.spherical_*` | `ur5` (`repos/dexforge-ur`) | 16 | — |
| 2 — general 6R (`ikgeo.general_6r`) | `ikgeo.general_6r` | `piper` (`repos/dexforge-agilex`) | 16 | `pq.rs` |
| 3 — joint-lock 7-DOF, SP6 inner | `jointlock.*` | `franka_panda` (`repos/dexforge-franka`); also `xarm7` | 128 | `consts.rs` |
| 4 — joint-lock 7-DOF, Raghavan-Roth inner | `jointlock.*` (`raghavan_roth` inner) | `rizon4` (`repos/dexforge-flexiv`) | 256 | `consts.rs`, `pq.rs` |

`seven_r.srs*` solvers (iiwa-like) have no in-repo reference yet; `inspect`
maps them to category 3 and says so — confirm `MAX_SOLUTIONS` against the
artifact before relying on it.

## Step 2 — scaffold (deterministic)

```sh
python codegen/scaffold.py --oem <oem> --arm <arm> --urdf <urdf> --base <base> --ee <ee> \
    [--artifact /tmp/<arm>_ik.py]
```

Creates the vendor crate if missing, copies `<arm>.urdf` and
`codegen/<arm>_ik.py` into `drivers/<arm>/` (building the artifact when
`--artifact` is omitted), registers the arm in `drivers/mod.rs` / `lib.rs`, and
writes `mod.rs`, `driver.rs` (stub), `manifest.yaml` (draft),
`codegen/generate_test_data.py` and `rust/tests/perf.rs`. The perf file is
created once with the shared `dexhal/perf/arm_timing.rs` harness; each scaffolded
arm appends its own `<arm>_arm_timing` test, skipped if already present. It always regenerates `arm.rs`: the
`ArmModel` impl (`NAME`, `JOINT_LIMITS`, `HAS_DYNAMICS`, every `flange_*` hook)
and `nominal_chain()`. Existing files are kept unless `--force`; use
`--only arm.rs` after changing the URDF or artifact. Follow the printed
"next steps".

It also writes the arm's **run-time plugin** `plugins/<arm>/` (`Cargo.toml` +
`src/lib.rs`): a `cdylib` named `dexforge_<oem>_<arm>` (package
`dexforge-<oem>-<arm>-plugin`, `_` → `-`) that calls
`dexhal_plugin::export_plugin!(<Arm>Driver)`. The scaffold adds `"plugins/<arm>"` to the
vendor workspace `members`. The matching `impl dexhal_plugin::PluginDriver for <Arm>Driver`
is in the scaffolded `driver.rs`, behind `#[cfg(feature = "plugin")]`. Hosts such as dexzero
load arms only this way: they have no compile-time dependency on any OEM crate. An arm without
a plugin can't be used, even in simulation. The scaffold only creates the vendor
`rust/Cargo.toml` when it is missing. If an existing vendor crate has no `plugin` feature, add
it by hand, as every in-repo vendor crate has:

```toml
[features]
plugin = ["std", "dep:dexhal-plugin"]

[dependencies]
dexhal-plugin = { path = "../../../dexhal/plugin", optional = true }
```

Use `--only plugin` to (re)create just the plugin crate for an arm scaffolded before this step
existed. Then paste the `PluginDriver` impl from
[`templates/arm/driver.rs.tmpl`](templates/arm/driver.rs.tmpl) into its `driver.rs`.

## Step 3 — agent translation

1. **`ik_solver.rs`.** Translate `codegen/<arm>_ik.py` following
   [`translate_ssik_artifact.md`](translate_ssik_artifact.md) and the reference
   arm's `ik_solver.rs`. Required signature (called by `arm.rs`):

   ```rust
   pub fn solve(
       target: &dexhal::math::Pose,
       max_solutions: Option<usize>,
       q_seed: Option<&[f64; DOF]>,
       respect_limits: bool,
       allow_refinement: bool,
       policy: dexhal::math::TolerancePolicy,
       refinement_max_iters: usize,
   ) -> [Option<[f64; DOF]>; MAX_SOLUTIONS]
   ```

   Respect joint limits when asked, order nearest-first when `q_seed` is given,
   guard every `acos`/`asin`/`sqrt` domain edge, and include the reference arm's
   IK tests against `test_data.bin` (`include_bytes!` + `crate::datasets::ik_cases`).
   `solve` is `ik_all`: it returns every solution, never early-exits and never
   locks to the seed (joint-lock arms run the full sweep; the seed only orders
   the result). Reuse the shared post-process (`closed_form::finish6` for 6-DOF
   closed-form arms, `math::jointlock` for spherical-inner joint-lock 7R arms)
   instead of copying helpers; see
   [`translate_ssik_artifact.md`](translate_ssik_artifact.md) §4 item 5.
   `ik_one` is `ArmModel::flange_one`, generated in `arm.rs` on top of
   `dexhal::math::single::{six_dof_one, seven_dof_one}`; `ik_solver.rs` supplies
   only the standard candidate source: `raw_candidates(target, policy)` (6-DOF,
   unfiltered closed-form candidates, never `solve` with refinement off) or
   `LOCKED_JOINT`, `LOCK_SAMPLES` and `lock_sample_solutions(target, v, policy)`
   (7-DOF). See [`translate_ssik_artifact.md`](translate_ssik_artifact.md) §4 item 3.
   For 7-DOF joint-lock arms, `ik_one` must provide the `Fast` and `Near` kinds
   (selected by an extra `kind: IkKind` argument, default `Fast`) described in
   [`translate_ssik_artifact.md`](translate_ssik_artifact.md) §4 item 7. `Near`
   holds the redundant joint at the seed value in all stages; `Fast` runs
   full-joint DLS first, then the seed-lock polish, then the sampled-lock
   stage. Every stage returns its first accepted solution. Leave the configurable
   joint-step continuity check to the owning `Arm`; do not hard-code the default
   π/2 bound in the generated solver. Do not generate a capped or FLOP-budgeted
   `ik_one`. For 6-DOF closed-form arms, use the `kind` rules in
   [`translate_ssik_artifact.md`](translate_ssik_artifact.md) §4 item 8 (no lock).
2. **`codegen/generate_code.py`** (categories 2–4): adapt the reference arm's
   script so it reads `codegen/<arm>_ik.py` and writes `../consts.rs` / `../pq.rs`;
   add `pub mod consts;` / `pub mod pq;` to `mod.rs` if the scaffold did not.
3. **`codegen/generate_test_data.py`**: the scaffolded script samples 500
   multi-solution poses. If the reference arm's script polishes solutions,
   splits strict / singular cases or enables refinement, mirror that.
4. **`manifest.yaml`**: replace every `TODO` from the OEM data; keep
   `driver: <arm>` and the scaffolded `version`. Check against
   [`dexhal/examples/manifest.yaml`](../dexhal/examples/manifest.yaml).
5. **`driver.rs`**: implement `ArmDriver` from the OEM protocol (see the mock
   driver): reject wrong buffer lengths with `ArmError`, fill `CoreState` via
   the zero-copy views, honour `manifest().control_modes`, and keep sockets /
   SDK calls behind `feature = "std"`, with any FFI in the wrapper crate (see
   Hard rules). Keep the scaffolded `PluginDriver` impl. If the driver gains a
   constructor argument (host, options), parse it from the `create(config, clock)` blob and
   keep the `clock` for deadlines; see `repos/dexforge-ur/rust/src/ur/plugin.rs`.
   `create_math` must keep working without hardware, because simulation uses only the
   manifest and the model.

## Step 4 — generate and verify

```sh
D=repos/dexforge-<oem>/rust/src/drivers/<arm>
python $D/codegen/generate_code.py                     # categories 2-4 only
python codegen/generate_dynamics.py --artifact $D/codegen/<arm>_ik.py --urdf $D/<arm>.urdf \
    --base <base> --ee <ee> --arm <arm> --output $D/generated_dynamics.rs
python $D/codegen/generate_test_data.py
python codegen/generate_dynamics_test_data.py --urdf $D/<arm>.urdf --base <base> --ee <ee> \
    --output-dir $D --arm <arm> --samples 1000 --seed 0  # only when HAS_DYNAMICS
cargo test --manifest-path repos/dexforge-<oem>/Cargo.toml
cargo build --release --manifest-path repos/dexforge-<oem>/Cargo.toml --workspace  # plugins/<arm> cdylib
```

The last command produces `repos/dexforge-<oem>/target/release/dexforge_<oem>_<arm>.{dll,so,dylib}`.
To check that it loads and simulates in dexzero, run dexzero's
`kernel/tests/horizon_bench.rs` with `DEXZERO_PLUGIN_PATH=<that dir>` and
`DEXZERO_BENCH_PLUGINS=dexforge_<oem>_<arm>` (`cargo test --release -p dexzero-kernel
--test horizon_bench -- --ignored --nocapture`).

`generate_dynamics.py` writes `generated_dynamics.rs` (FK, Jacobian and,
with a URDF, the dynamics). Without `<inertial>` data the scaffold sets
`HAS_DYNAMICS = false`: still run `generate_dynamics.py` (FK/Jacobian), skip the
Pinocchio step.

What the generator emits, so you can read a failure:

- `fk` and `jacobian` come from the ssik artifact. `gravity`, `mass_matrix` and
  `coriolis` come from the URDF `<inertial>` blocks on the `<base>` → `<ee>`
  chain; links joined by fixed joints are merged into the moving link they
  ride on.
- `gravity` and `mass_matrix` are `sympy.cse()` closed forms. `coriolis` is a
  recursive Newton-Euler pass written out as a straight-line program (a few
  hundred `let` lines, no branches or loops). It needs no per-arm tuning and
  takes seconds to generate for a 7-DOF arm. Do not replace it with a
  hand-written version or a Christoffel-symbol expansion.
- `inverse_dynamics` is `M qdd + coriolis + gravity` from those three.

The URDF feeds `arm.rs`, `generated_dynamics.rs` and the Pinocchio dataset.
After any URDF edit, including a change to the number of digits in an `rpy`
or `xyz` value, rerun `scaffold.py --only arm.rs` and every Step 4 generator
together; if the edit touches joint origins or axes, rebuild the ssik artifact
first (Step 1). The `dynamics_parity` test in the arm's `mod.rs` compares against Pinocchio at `1e-9`;
outputs from the same URDF agree to about `1e-13`. A parity error between
`1e-9` and `1e-6` means the generated dynamics and the dataset came from
different URDF revisions (rounding `pi/2` to eight digits is enough), so
regenerate both. A larger error is usually a joint order, gravity sign or
base/ee mismatch; see the conventions at the top of
`generate_dynamics_test_data.py`.

Iterate on compile errors, FK/IK tolerance failures and dynamics-parity failures
by fixing `ik_solver.rs`, `driver.rs`, `manifest.yaml` or the generator inputs
— never by loosening tolerances or editing generated files — until every test
passes. Finish with a summary of the files written, the family, and any OEM
facts you had to assume.
