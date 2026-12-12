"""Aggregate results/figdata/*.csv into publication tables + a manifest.

Reads the per-figure data written by ``scripts/make_figures.py`` (run that
first) and writes curated tables to ``results/tables/*.csv`` plus
``results/manifest.json`` recording headline derived values and the seed
provenance of every figure-data file.  Deterministic: no timestamps, so
re-running produces byte-identical outputs when inputs are unchanged.

Usage (from the repository root):
    python scripts/make_figures.py   # if results/figdata is missing/stale
    python scripts/make_tables.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cmg.estimators import ulam_fit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGDATA = ROOT / "results" / "figdata"
TABLES = ROOT / "results" / "tables"

# Seed / source provenance per figure-data file (from make_figures.py).
SOURCES = {
    "fig_dim2": "Phase 27; seeds 31000,31001 (+N offset), exact-N 2D sprinklings",
    "fig_dim3": "Phase 27; seeds 32000+N//100+sd, exact-N 3D diamonds",
    "fig_dim4": "Phases 5/27; seed 33000+N per size, 4D diamonds",
    "fig_sliced": "Phase 2; seeds 310-312 (L=3), 410-412 (L=4), rho=120, walk RNG 99",
    "fig_bw_traj": "Phase 4; deterministic (XX chain N=800, L=80, sigma=7)",
    "fig_thermal": "Phase 29; deterministic (XX chain N=800, L=80)",
    "fig_xxzvel": "Phase 65; deterministic ED (periodic XXZ, N=16)",
    "fig_persist": "Phase 13; seed 555, rho=120, hw=2, k=10",
    "fig_ballcoeff": "Phases 21/23; diamond seed 8600 (+T*100), flat seed 8600",
    "fig_heightcorr": "Phases 38/40; flat seed 8600, diamond seed 9500",
    "fig_kpz": "Phase 50; seeds 61000+10*T*1000+s for s in 0..299",
    "fig_kpz2": "Phase 50; same data as fig_kpz plus KPZ T^(1/3) reference",
    "fig_palm": "Summary of Phases 36-73 (Paper III table); Direct bars recomputed in fig_ballcoeff",
}
PALM_SOURCES = {
    "Gaussian indep.": "Phase 36",
    "Joint step-binned": "Phases 57, 68 (corrected)",
    "m=0 factorized": "Phase 73",
    "Synthetic height field": "Phases 70, 67 (full slab)",
    "Direct": "Phases 21-23 / recomputed in fig_ballcoeff",
}


def read_fig(name):
    p = FIGDATA / f"{name}.csv"
    if not p.exists():
        raise SystemExit(f"missing {p} — run `python scripts/make_figures.py` first")
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_table(name, header, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote results/tables/{name}.csv ({len(rows)} rows)")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    headline = {}

    # --- dimension estimators (fig_dim2/3/4) ---
    d2 = read_fig("fig_dim2")
    Ns = np.array([float(r["N"]) for r in d2])
    Lm = np.array([float(r["L_mean"]) for r in d2])
    a, b, pure = ulam_fit(Ns, Lm)
    headline["ulam_intercept_a"] = a
    headline["ulam_slope_b"] = b
    headline["dim2_pure_power_d"] = 1.0 / pure
    d3 = read_fig("fig_dim3")
    N3 = np.array([float(r["N"]) for r in d3]); L3 = np.array([float(r["L_mean"]) for r in d3])
    slope3 = float(np.polyfit(np.log(N3), np.log(L3), 1)[0])
    headline["dim3_pure_power_d"] = 1.0 / slope3
    headline["dim3_L_over_N13_largest"] = float(L3[-1] / N3[-1] ** (1 / 3))
    d4 = read_fig("fig_dim4")
    N4 = np.array([float(r["N"]) for r in d4]); L4 = np.array([float(r["Lmax"]) for r in d4])
    ratio4 = L4 / (N4 ** 0.25 * np.log(N4) ** 0.302)
    headline["dim4_ratio_largest"] = float(ratio4[-1])
    headline["dim4_ratio_mean"] = float(ratio4.mean())
    write_table("table_dimension_estimators",
                ["dimension", "estimator", "result", "source"],
                [
                    ["2D", "Ulam intercept a (exact 2)", f"{a:.4f}", "fig_dim2 (Phase 27)"],
                    ["2D", "Ulam slope b", f"{b:.4f}", "fig_dim2 (Phase 27)"],
                    ["2D", "pure-power d_chain", f"{1/pure:.4f}", "fig_dim2 (Phase 27)"],
                    ["3D", "pure-power d_chain", f"{1/slope3:.4f}", "fig_dim3 (Phase 27)"],
                    ["3D", "L/N^(1/3) at largest N", f"{headline['dim3_L_over_N13_largest']:.4f}", "fig_dim3 (Phase 27)"],
                    ["4D", "L/[N^1/4 (ln N)^0.302] at largest N", f"{ratio4[-1]:.4f}", "fig_dim4 (Phases 5/27)"],
                    ["4D", "L/[N^1/4 (ln N)^0.302] mean", f"{ratio4.mean():.4f}", "fig_dim4 (Phases 5/27)"],
                ])

    # --- slice spectral dimension (fig_sliced) ---
    sl = read_fig("fig_sliced")
    write_table("table_slice_spectral", ["L", "seed", "ds"],
                [[r["L"], r["seed"], r["ds"]] for r in sl])
    for L in ["3.0", "4.0"]:
        vals = [float(r["ds"]) for r in sl if r["L"] == L]
        headline[f"slice_ds_mean_L{int(float(L))}"] = float(np.mean(vals))
        headline[f"slice_ds_std_L{int(float(L))}"] = float(np.std(vals, ddof=1))

    # --- thermal velocity (fig_thermal) ---
    th = read_fig("fig_thermal")
    rows = []
    maxrel = 0.0
    for r in th:
        v = float(r["v_kernel"]); f = float(r["formula"])
        rel = abs(v - f) / f
        maxrel = max(maxrel, rel)
        rows.append([r["beta"], v, f, rel])
    headline["thermal_max_rel_err"] = maxrel
    write_table("table_thermal_velocity", ["beta", "v_kernel", "formula", "rel_err"], rows)

    # --- XXZ velocities (fig_xxzvel) ---
    xx = read_fig("fig_xxzvel")
    rows = []
    maxrel = 0.0
    for r in xx:
        v = float(r["v_twist_gap"]); bb = float(r["v_bethe"])
        maxrel = max(maxrel, abs(v - bb) / bb)
        rows.append([r["Delta"], v, bb, abs(v - bb) / bb])
    headline["xxz_max_rel_err_vs_bethe"] = maxrel
    write_table("table_xxz_velocities", ["Delta", "v_twist_gap", "v_bethe", "rel_err"], rows)

    # --- ball coefficients / palm ---
    bc = read_fig("fig_ballcoeff")
    write_table("table_ballcoeff", ["geometry", "r_over_ell", "coeff_per_interface"],
                [[r["geometry"], r["r_over_ell"], r["coeff_per_interface"]] for r in bc])
    palm = read_fig("fig_palm")
    write_table("table_palm", ["method", "flat_C1", "diamond_C1", "source"],
                [[r["method"], r["flat_C1"], r["diamond_C1"], PALM_SOURCES.get(r["method"], "")] for r in palm])
    direct = {r["method"]: r for r in palm if r["method"] == "Direct"}
    if direct:
        headline["direct_flat_C1"] = float(direct["Direct"]["flat_C1"])
        headline["direct_diamond_C1"] = float(direct["Direct"]["diamond_C1"])

    # --- height correlations / KPZ ensemble ---
    hc = read_fig("fig_heightcorr")
    write_table("table_heightcorr", ["bin_center_over_ell", "flat_corr", "diamond_corr"],
                [[r["bin_center_over_ell"], r["flat_corr"], r["diamond_corr"]] for r in hc])
    kpz = read_fig("fig_kpz")
    write_table("table_kpz_ensemble", ["T", "mean_H", "std_H", "skew_H"],
                [[r["T"], r["mean_H"], r["std_H"], r["skew_H"]] for r in kpz])
    Ts = np.array([float(r["T"]) for r in kpz]); stds = np.array([float(r["std_H"]) for r in kpz])
    for lo in [2.0, 4.0]:
        m = Ts >= lo
        headline[f"kpz_beta_fit_Tge{int(lo)}"] = float(np.polyfit(np.log(Ts[m]), np.log(stds[m]), 1)[0])

    manifest = {
        "generated_by": "scripts/make_tables.py (from results/figdata/*.csv produced by scripts/make_figures.py)",
        "sources": SOURCES,
        "tables": {
            "table_dimension_estimators": "derived fits from fig_dim2/fig_dim3/fig_dim4",
            "table_slice_spectral": "fig_sliced per-seed values",
            "table_thermal_velocity": "fig_thermal plus derived rel_err",
            "table_xxz_velocities": "fig_xxzvel plus derived rel_err",
            "table_ballcoeff": "fig_ballcoeff",
            "table_palm": "fig_palm plus per-method phase sources",
            "table_heightcorr": "fig_heightcorr",
            "table_kpz_ensemble": "fig_kpz",
        },
        "headline_values": headline,
    }
    with open(ROOT / "results" / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print("wrote results/manifest.json")
    print(json.dumps(headline, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
