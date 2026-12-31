"""Run the documented CPU replay from outside the repository."""

import subprocess
import sys
from pathlib import Path


REPLAY = Path(__file__).resolve().parents[1] / "scripts/reproduce_table1.py"


def test_table1_replay(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", str(REPLAY), "--check"],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    output = result.stdout
    for expected in (
        "Pass@1 15.6% → 28.0%",
        "AVG 35.1% → 44.8% (+9.7 pp)",
        "Pass@1 66/66",
        "Pass@8 61/66",
        "Pass@32 55/66",
        "SePT Pass@16 53.14% > Base Model Pass@32 52.29%",
        "42.62% weight",
        "29.56% → 52.33%",
        "9.70 / 12.36 pp = 78.5%",
        "Table 1 checks passed.",
    ):
        assert expected in output
    rows = [line.split() for line in output.splitlines() if line.strip()]
    for name in ("math500", "amc23", "aime", "aime25", "olympiadbench", "minerva"):
        assert sum(row[0] == name and len(row) == 10 for row in rows) == 11
    families = output.split("Family means\n")[1].split("\n\n")[0]
    assert {line.split()[0] for line in families.splitlines()} == {
        "Gemma4",
        "Qwen",
        "Llama",
        "DeepSeek",
        "Phi",
    }
