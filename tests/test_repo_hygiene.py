"""Check source hygiene and syntax without importing GPU modules."""

import py_compile
import re
import subprocess
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "sept/recipe/sept"
EXAMPLES = ROOT / "sept/examples"
REPLAY = ROOT / "scripts/reproduce_table1.py"


def test_python_sources_compile(tmp_path):
    paths = sorted(RECIPE.rglob("*.py"))
    assert paths, RECIPE
    for path in [*paths, REPLAY]:
        relative = path.relative_to(ROOT)
        target = tmp_path / relative.with_suffix(".pyc")
        py_compile.compile(str(path), cfile=str(target), dfile=str(relative), doraise=True)


def test_recipe_configs():
    paths = sorted((RECIPE / "config").rglob("*.yaml"))
    assert paths
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if path.name == "sept_generation.yaml":
            assert config["rollout"]["multi_turn"]["enable"] is False


def test_shell_syntax():
    paths = sorted(EXAMPLES.rglob("*.sh"))
    assert paths
    for path in paths:
        subprocess.run(["bash", "-n", str(path)], check=True)


PRIVATE_PATH = re.compile(r"/(?:home/[^/\s]+|\d{9})", re.I)
TRACE = re.compile(r"\bset\s+(?:-[a-zA-Z]*x[a-zA-Z]*\b|-o\s+xtrace\b)")
ASSIGNMENT = re.compile(r"""\bSWANLAB_API_KEY['"]?\]?\s*[:=]\s*['"]?([^\s'";,]*)""", re.I)
PLACEHOLDERS = {"", "your_swanlab_api_key", "your_api_key", "placeholder", "<your_api_key>"}


def test_no_private_paths_credentials_or_shell_tracing():
    issues = []
    for path in sorted([REPLAY, *EXAMPLES.rglob("*"), *RECIPE.rglob("*")]):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            location = f"{path.relative_to(ROOT)}:{line_no}"
            if PRIVATE_PATH.search(line):
                issues.append(f"{location} private path")
            if TRACE.search(line):
                issues.append(f"{location} shell tracing")
            for match in ASSIGNMENT.finditer(line):
                value = match.group(1).lower()
                if value not in PLACEHOLDERS and not re.fullmatch(r"\$(?:\w+|\{\w+\})", value):
                    issues.append(f"{location} embedded tracking credential")
    assert not issues, "\n".join(issues)
