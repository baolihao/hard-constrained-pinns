from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_legacy_notebooks_and_system_junk_are_absent() -> None:
    assert not list(ROOT.rglob("*.ipynb"))
    assert not list(ROOT.rglob("*.mat"))
    assert not list(ROOT.rglob("*.npy"))
    assert not list(ROOT.rglob("*.pt"))
    assert not list(ROOT.rglob(".DS_Store"))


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
