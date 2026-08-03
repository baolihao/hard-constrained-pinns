import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [Path(name) for name in result.stdout.split("\0") if name]


def test_notebooks_and_system_junk_are_not_tracked() -> None:
    forbidden_suffixes = {".ipynb", ".mat", ".npy", ".pt"}
    forbidden = [
        path
        for path in _tracked_files()
        if path.suffix in forbidden_suffixes or path.name == ".DS_Store"
    ]
    assert not forbidden


def test_only_canonical_matlab_generators_remain() -> None:
    assert not (ROOT / "Code").exists()
    assert not (ROOT / "Chebfun_Code").exists()
    generators = ROOT / "matlab" / "generate_reference"
    assert (generators / "generate_all.m").exists()
    assert (generators / "generate_belousov_zhabotinsky.m").exists()


def test_publication_files_exist() -> None:
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("BSD 3-Clause License")
    assert (ROOT / ".github" / "workflows" / "ci.yml").exists()


def test_new_implementation_has_no_personal_absolute_paths() -> None:
    roots = [ROOT / "src", ROOT / "configs", ROOT / "tests", ROOT / "matlab"]
    candidates = [
        path
        for directory in roots
        for path in directory.rglob("*")
        if path.is_file() and path.suffix in {".py", ".yaml", ".m", ".md"}
    ]
    mac_home_prefix = "/" + "Users/"
    linux_home_prefix = "/" + "home/"
    for path in candidates:
        content = path.read_text(encoding="utf-8")
        assert mac_home_prefix not in content, path
        assert linux_home_prefix not in content, path
