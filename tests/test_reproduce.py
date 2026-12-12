"""Repository-level reproducibility guards (Audit 3 regressions).

These tests encode the failure modes fixed in Audit 3 so they cannot
silently return: broken README paths, hardcoded absolute paths,
exec(open(...)) script sharing, and unprovenanced figures.
"""
import csv
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_readme_python_paths_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    paths = re.findall(r"python\s+(scripts/\S+\.py)", readme)
    assert paths, "no scripts/ entry points found in README"
    for p in paths:
        assert (ROOT / p).exists(), f"README entry point missing: {p}"


def test_no_absolute_paths_in_scripts():
    bad = []
    for f in (ROOT / "scripts").glob("*.py"):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"[A-Za-z]:\\", line):
                bad.append(f"{f.name}:{i}: {line.strip()}")
    assert not bad, "hardcoded absolute paths:\n" + "\n".join(bad)


def test_no_exec_open_sharing():
    bad = []
    for f in (ROOT / "scripts").glob("*.py"):
        if "exec(open" in f.read_text(encoding="utf-8"):
            bad.append(f.name)
    assert not bad, f"exec(open(...)) sharing remains in: {bad}"


def test_all_scripts_duplicate_absent():
    assert not (ROOT / "scripts" / "all_scripts.py").exists()


def test_figure_pdfs_have_matching_csvs():
    pdfs = sorted(p.stem for p in (ROOT / "latex" / "figs").glob("*.pdf"))
    csvs = sorted(p.stem for p in (ROOT / "results" / "figdata").glob("*.csv"))
    assert pdfs == csvs, f"pdf/csv mismatch: pdfs={pdfs} csvs={csvs}"
    assert len(pdfs) == 13


def _rows(name):
    with open(ROOT / "results" / "figdata" / f"{name}.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def test_fig_dim2_uclam_intercept():
    rows = _rows("fig_dim2")
    Ns = np.array([float(r["N"]) for r in rows])
    Lm = np.array([float(r["L_mean"]) for r in rows])
    x = Ns ** (-1 / 3)
    y = Lm / np.sqrt(Ns)
    b, a = np.polyfit(x, y, 1)
    assert a == pytest.approx(2.0, abs=0.1)  # exact Ulam constant


def test_fig_thermal_formula_accuracy():
    rows = _rows("fig_thermal")
    rel = max(abs(float(r["v_kernel"]) - float(r["formula"])) / float(r["formula"]) for r in rows)
    assert rel < 0.01  # published claim: <0.2%


def test_fig_xxzvel_matches_bethe():
    rows = _rows("fig_xxzvel")
    for r in rows:
        assert float(r["v_twist_gap"]) == pytest.approx(float(r["v_bethe"]), abs=0.02)


def test_fig_kpz_std_grows():
    rows = _rows("fig_kpz")
    stds = [float(r["std_H"]) for r in rows]
    assert stds[-1] > stds[0]


def test_tables_and_manifest():
    import json

    tables = sorted(p.stem for p in (ROOT / "results" / "tables").glob("*.csv"))
    assert tables == [
        "table_ballcoeff", "table_dimension_estimators", "table_heightcorr",
        "table_kpz_ensemble", "table_palm", "table_slice_spectral",
        "table_thermal_velocity", "table_xxz_velocities",
    ]
    manifest = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
    hv = manifest["headline_values"]
    assert hv["ulam_intercept_a"] == pytest.approx(2.0, abs=0.05)
    assert hv["thermal_max_rel_err"] < 0.01
    assert hv["xxz_max_rel_err_vs_bethe"] < 0.01
    assert hv["slice_ds_mean_L3"] == pytest.approx(1.807, abs=0.02)
    assert hv["slice_ds_mean_L4"] == pytest.approx(1.860, abs=0.02)
