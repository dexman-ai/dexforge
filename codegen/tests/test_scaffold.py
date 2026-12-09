"""Tests for ``codegen/scaffold.py`` (template rendering into a temp vendor tree)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("sympy")
ssik = pytest.importorskip("ssik")

_CODEGEN = Path(__file__).resolve().parent.parent
_REPO = _CODEGEN.parent
sys.path.insert(0, str(_CODEGEN))
import scaffold as S  # noqa: E402

UR5_URDF = _CODEGEN / "tests" / "fixtures" / "ur5.urdf"
UR5_ARTIFACT = Path(ssik.__file__).resolve().parent / "prebuilt" / "ur5_ik.py"


def test_render_requires_every_placeholder():
    assert S.render("a {{x}} b {{{y}}}", {"x": 1, "y": "Z"}) == "a 1 b {Z}"
    with pytest.raises(KeyError):
        S.render("{{missing}}", {})


def test_render_sections():
    tmpl = "a\n{{#on}}\nkeep {{x}}\n{{/on}}\n    {{#off}}\ndrop\n    {{/off}}\nb\n"
    assert S.render(tmpl, {"on": True, "off": False, "x": 1}) == "a\nkeep 1\nb\n"
    with pytest.raises(KeyError):
        S.render("{{#missing}}\nx\n{{/missing}}\n", {})


# What the `arm.rs` template emits for 6R and 7R arms, using ssik's bundled artifacts. Each vendor
# repository checks that its committed `arm.rs` is exactly the template output.
@pytest.mark.parametrize("arm, dof", [("ur5", 6), ("franka_panda", 7)])
def test_arm_rs_template_by_joint_count(arm, dof):
    artifact = Path(ssik.__file__).resolve().parent / "prebuilt" / f"{arm}_ik.py"
    info = S.inspect_artifact(artifact, arm)
    assert info.dof == dof
    generated = S.generate_arm_rs(info, artifact, True)
    if dof == 6:
        assert "|| ik_solver::raw_candidates(target, policy)" in generated
        assert "LOCKED_JOINT" not in generated
    else:
        assert "|v| ik_solver::lock_sample_solutions(target, v, policy)" in generated
        # `Arm::ik_one` needs the lock joint to hold it during a calibrated polish.
        assert "const LOCKED_JOINT: Option<usize> = Some(ik_solver::LOCKED_JOINT);" in generated
    # flange_one must take unfiltered candidates, never the FK-gated `solve` output.
    assert generated.count("ik_solver::solve(") == 1


@pytest.mark.parametrize(
    "value, literal",
    [(1.0, "1.0"), (-0.425, "-0.425"), (6.123233995736766e-17, "6.123233995736766e-17"), (3, "3.0")],
)
def test_rust_f64(value, literal):
    assert S.rust_f64(value) == literal
    assert float(literal) == float(value)


def test_struct_name():
    assert S.struct_name("ur5") == "Ur5"
    assert S.struct_name("franka_panda") == "FrankaPanda"


@pytest.fixture(scope="module")
def ur5_scaffold(tmp_path_factory):
    if not UR5_URDF.is_file() or not UR5_ARTIFACT.is_file():
        pytest.skip("ur5 URDF / ssik prebuilt not available")
    repos = tmp_path_factory.mktemp("repos")
    res = S.scaffold("ur", "ur5", UR5_URDF, "base_link", "ee_link", artifact=UR5_ARTIFACT, repos_dir=repos)
    return res


def test_scaffold_writes_the_crate_layout(ur5_scaffold):
    lay = ur5_scaffold.layout
    expected = [
        lay.vendor_dir / "Cargo.toml",
        lay.vendor_dir / "README.md",
        lay.crate_dir / "Cargo.toml",
        lay.crate_dir / "manifest.yaml",
        lay.crate_dir / "src" / "lib.rs",
        lay.drivers_dir / "mod.rs",
        lay.driver_dir / "mod.rs",
        lay.driver_dir / "arm.rs",
        lay.driver_dir / "driver.rs",
        lay.driver_dir / "ur5.urdf",
        lay.codegen_dir / "ur5_ik.py",
        lay.codegen_dir / "generate_test_data.py",
    ]
    for path in expected:
        assert path.is_file(), path
    assert not (lay.codegen_dir / "__pycache__").exists()
    for path in expected:
        if path.suffix in (".rs", ".toml", ".yaml", ".md") or path.name == "generate_test_data.py":
            assert not re.search(r"\{\{\w+\}\}", path.read_text(encoding="utf-8")), path


def test_scaffold_depends_on_dexhal_by_git_tag(ur5_scaffold):
    """The vendor repository must build on its own: no path into a dexforge checkout."""
    lay = ur5_scaffold.layout
    dexhal = S.dexhal_version(_REPO)
    cargo = (lay.crate_dir / "Cargo.toml").read_text(encoding="utf-8")
    dep = f'{{ git = "{S.DEXHAL_GIT}", tag = "v{dexhal}" }}'
    assert f"dexhal = {dep}" in cargo
    assert f"[dev-dependencies]\ndexhal-testkit = {dep}" in cargo
    assert "path =" not in cargo.replace('path = "src/lib.rs"', "")
    assert (lay.vendor_dir / "requirements.txt").read_text(encoding="utf-8") == (
        f"dexforge @ git+{S.DEXHAL_GIT}@v{dexhal}\n"
    )
    assert "/target" in (lay.vendor_dir / ".gitignore").read_text(encoding="utf-8")


def test_scaffold_writes_no_machine_specific_paths(ur5_scaffold):
    lay = ur5_scaffold.layout
    checkout, repos = str(_REPO.resolve()), str(lay.vendor_dir.parent.resolve())
    for path in lay.vendor_dir.rglob("*"):
        if path.is_file() and path.suffix in (".rs", ".toml", ".yaml", ".md", ".txt", ".py"):
            text = path.read_text(encoding="utf-8")
            assert checkout not in text, path
            assert repos not in text, path
    script = (lay.codegen_dir / "generate_test_data.py").read_text(encoding="utf-8")
    assert "from codegen.ik_test_data import IKCase, write_ik_test_data" in script
    assert "DEXFORGE_ROOT" not in script


def test_scaffold_next_steps_are_relative_to_the_vendor_repo(ur5_scaffold):
    steps = S._next_steps(ur5_scaffold)
    assert "python rust/src/drivers/ur5/codegen/generate_test_data.py" in steps
    assert "python -m codegen.generate_dynamics --artifact rust/src/drivers/ur5/codegen/ur5_ik.py" in steps
    assert steps.rstrip().endswith("cargo test")
    assert str(ur5_scaffold.layout.vendor_dir.parent) not in steps


def test_scaffold_arm_rs_implements_arm_model(ur5_scaffold):
    arm = (ur5_scaffold.layout.driver_dir / "arm.rs").read_text(encoding="utf-8")
    assert "impl ArmModel<DOF, MAX_SOLUTIONS> for Ur5" in arm
    assert 'const NAME: &\'static str = "ur5";' in arm
    assert "pub const DOF: usize = 6;" in arm
    assert "pub const MAX_SOLUTIONS: usize = 16;" in arm
    assert "const HAS_DYNAMICS: bool = true;" in arm
    for hook in ("flange_fk", "flange_jacobian", "flange_all", "flange_one", "flange_gravity",
                 "flange_mass_matrix", "flange_coriolis", "flange_inverse_dynamics"):
        assert f"fn {hook}(" in arm
    assert "use super::{generated_dynamics, generated_kinematics, ik_solver};" in arm
    assert "single::six_dof_one::<Self, MAX_SOLUTIONS>(" in arm
    assert "seven_dof_one" not in arm
    assert len(re.findall(r"^        Some\(\(", arm, re.M)) == 6


def test_scaffold_registers_the_arm(ur5_scaffold):
    lay = ur5_scaffold.layout
    assert "pub mod ur5;" in (lay.drivers_dir / "mod.rs").read_text(encoding="utf-8")
    assert "pub use drivers::ur5::{Ur5, Ur5Driver};" in (lay.crate_dir / "src" / "lib.rs").read_text(
        encoding="utf-8"
    )
    mod_rs = (lay.driver_dir / "mod.rs").read_text(encoding="utf-8")
    assert "mod dynamics_parity;" in mod_rs
    driver = (lay.driver_dir / "driver.rs").read_text(encoding="utf-8")
    assert 'include_str!("../../../manifest.yaml")' in driver


def test_scaffold_manifest_draft(ur5_scaffold):
    text = ur5_scaffold.layout.manifest.read_text(encoding="utf-8")
    assert re.search(r"^driver: ur5\b", text, re.M)
    assert 'version: "0.4"' in text
    assert "velocity: [" + ", ".join(["3.141592653589793"] * 6) + "]" in text  # UR5e: pi rad/s
    assert "effort: [150.0, 150.0, 150.0, 28.0, 28.0, 28.0]" in text
    assert "has_static_inertials: true" in text
    assert "TODO" in text  # agent-supplied fields stay explicit


def test_scaffold_keeps_existing_files_unless_forced(ur5_scaffold, tmp_path):
    lay = ur5_scaffold.layout
    driver = lay.driver_dir / "driver.rs"
    driver.write_text("// agent edits\n", encoding="utf-8")
    arm = lay.driver_dir / "arm.rs"
    arm.write_text("// stale\n", encoding="utf-8")
    res = S.scaffold(
        "ur", "ur5", lay.urdf, "base_link", "ee_link", repos_dir=lay.vendor_dir.parent
    )
    assert driver.read_text(encoding="utf-8") == "// agent edits\n"
    assert driver in res.skipped
    assert "impl ArmModel" in arm.read_text(encoding="utf-8")  # always regenerated
    lib = (lay.crate_dir / "src" / "lib.rs").read_text(encoding="utf-8")
    assert lib.count("pub use drivers::ur5::") == 1
    assert (lay.drivers_dir / "mod.rs").read_text(encoding="utf-8").count("pub mod ur5;") == 1


def test_scaffold_writes_perf_test(ur5_scaffold):
    lay = ur5_scaffold.layout
    text = (lay.crate_dir / "tests" / "perf.rs").read_text(encoding="utf-8")
    assert "use dexhal_testkit::arm_timing;" in text
    assert "#[path" not in text  # the harness comes from the dexhal-testkit crate, not a local file
    assert "use dexforge_ur_core::Ur5;" in text
    assert "fn ur5_arm_timing()" in text
    assert 'measure::<Ur5, 6, 16>("ur5");' in text
    assert "repos/" not in text


def test_perf_test_appends_each_arm_once(tmp_path):
    values = {
        "oem": "flexiv", "crate_ident": "dexforge_flexiv_core",
        "arm": "rizon4", "struct_name": "Rizon4", "dof": 7, "max_solutions": 8,
    }
    path = tmp_path / "tests" / "perf.rs"
    S._write_perf_test(path, values, [])
    S._write_perf_test(path, {**values, "arm": "rizon10", "struct_name": "Rizon10"}, [])
    S._write_perf_test(path, values, [])  # already present: no duplicate
    text = path.read_text(encoding="utf-8")
    assert text.count("use dexhal_testkit::arm_timing;") == 1
    assert text.count("fn rizon4_arm_timing()") == 1
    assert text.count("fn rizon10_arm_timing()") == 1
    assert "measure::<Rizon10, 7, 8>(\"rizon10\");" in text


def test_scaffold_rejects_mismatched_links(tmp_path):
    if not UR5_URDF.is_file() or not UR5_ARTIFACT.is_file():
        pytest.skip("ur5 URDF / ssik prebuilt not available")
    with pytest.raises(ValueError, match="does not match"):
        S.scaffold("ur", "ur5", UR5_URDF, "base_link", "tool0", artifact=UR5_ARTIFACT, repos_dir=tmp_path)


def test_scaffold_without_dexhal_source_fails_before_writing(tmp_path):
    """The pip-installed package has no dexhal: fail with a clear message and leave nothing behind."""
    fake_install = tmp_path / "site-packages"
    fake_install.mkdir()
    repos = tmp_path / "repos"
    repos.mkdir()
    with pytest.raises(ValueError, match="source checkout"):
        S.scaffold("acme", "acme6", UR5_URDF, "base_link", "ee_link", repos_dir=repos, repo_root=fake_install)
    assert list(repos.iterdir()) == []


def test_scaffold_default_repos_dir_is_the_checkout_parent(tmp_path):
    if not UR5_URDF.is_file() or not UR5_ARTIFACT.is_file():
        pytest.skip("ur5 URDF / ssik prebuilt not available")
    checkout = tmp_path / "work" / "dexforge"
    (checkout / "dexhal").parent.mkdir(parents=True)
    import shutil

    shutil.copytree(_REPO / "dexhal" / "src", checkout / "dexhal" / "src")
    shutil.copyfile(_REPO / "dexhal" / "Cargo.toml", checkout / "dexhal" / "Cargo.toml")
    res = S.scaffold(
        "ur", "ur5", UR5_URDF, "base_link", "ee_link", artifact=UR5_ARTIFACT,
        only=["arm.rs"], repo_root=checkout, dexhal_tag="v9.9.9",
    )
    assert res.layout.vendor_dir == (tmp_path / "work" / "dexforge-ur").resolve()
    assert (res.layout.driver_dir / "arm.rs").is_file()
