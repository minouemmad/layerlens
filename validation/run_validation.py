"""Regenerate every number and figure quoted in the docs.

    python -m validation.run_validation        (a few minutes, one CPU core)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from layerlens import Layer, Stack, Substrate, coherent, metal, semiconductor
from layerlens.fit import fit, load_spectrum, rmse
from layerlens.materials import METALS
from layerlens.presets import tiptau_dbr

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "figures"
NAMES = ["scale", "spacer", "ti", "alpha_10um", "alpha_power"]
START = [0.98, 500.0, 2.0, 1.7, 0.7]
BOUNDS = [(0.9, 1.1), (300, 700), (0, 200), (0, 100), (0, 4)]
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def cross_check(count=5000):
    try:
        import tmm
    except ImportError:
        return None
    rng = np.random.default_rng(0)
    worst, layers_total = 0.0, 0
    for _ in range(count):
        m = int(rng.integers(1, 12))
        n = [1.0] + [rng.uniform(1.3, 4) + 1j * rng.choice([0, rng.uniform(0, 3)])
                     for _ in range(m)] + [rng.uniform(1.3, 4)]
        d = rng.uniform(5, 600, m)
        angle, wl, pol = rng.uniform(0, 1.4), rng.uniform(500, 12000), rng.choice(["s", "p"])
        ours = coherent(np.array(n, complex)[:, None], d, wl, angle, pol)
        ref = tmm.coh_tmm(pol, n, [np.inf, *d, np.inf], angle, wl)
        worst = max(worst, abs(ours["R"][0] - ref["R"]), abs(ours["T"][0] - ref["T"]))
        layers_total += m
    return {"random_stacks": count, "layers": layers_total, "max_abs_error_R_or_T": float(worst)}


def measured():
    wl, r = load_spectrum(ROOT / "data/measured/tiptau_dbr_reflectance.csv", 2.5, 12)
    sub = slice(None, None, 5)
    full = fit(tiptau_dbr, NAMES, START, BOUNDS, wl[sub], r[sub])
    part = fit(tiptau_dbr, NAMES, START, BOUNDS, wl[sub], r[sub], window=(2.5, 7))
    best, held = tiptau_dbr(**full["params"]), tiptau_dbr(**part["params"])
    out = {"points": int(len(wl)),
           "nominal_rmse": rmse(tiptau_dbr(), wl, r),
           "fit": full, "fit_rmse_all_points": rmse(best, wl, r),
           "holdout": {"fit_window_um": [2.5, 7], "test_window_um": [7, 12],
                       "train_rmse": rmse(held, wl, r, (2.5, 7)),
                       "test_rmse": rmse(held, wl, r, (7, 12)), "params": part["params"]}}

    fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    sim = best.solve(wl * 1000)["R"]
    old = tiptau_dbr().solve(wl * 1000)["R"]
    ax[0].plot(wl, r, color="#111111", lw=1.4, label="measured")
    ax[0].plot(wl, old, color="#aaaaaa", lw=0.9, label="as designed (239 nm spacer)")
    ax[0].plot(wl, sim, color="#d9480f", lw=1.3, label="calibrated model")
    ax[0].set_ylabel("Reflectance")
    ax[0].set_ylim(0.3, 1.02)
    ax[0].legend(ncol=3, loc="lower right", frameon=False)
    ax[0].set_title("Metal-backed GaSb/AlAsSb DBR: model vs. measurement")
    ax[1].plot(wl, sim - r, color="#d9480f", lw=0.8)
    ax[1].set_ylabel("residual")
    ax[1].set_xlabel("Wavelength (µm)")
    ax[1].set_xlim(2.5, 12)
    save(fig, "measured_vs_model.png")
    return out, best


def interpret(best):
    wl = np.linspace(2900, 3300, 2001)
    res = best.solve(wl)
    res0 = int(np.argmin(res["R"]))
    wl0 = float(wl[res0])
    z, e2, edges = best.field(wl0)
    names = [f.name for f in best.films][::-1]
    absorbed = res["layer_A"][:, res0]
    shares = {}
    for f, a in zip(best.films, absorbed):
        shares[f.name] = shares.get(f.name, 0) + float(a)
    shares["substrate"] = float(res["A"][res0] - absorbed.sum())

    fig, ax = plt.subplots(figsize=(11, 3.4))
    colors = {"GaSb": "#4c6ef5", "AlAsSb": "#a5d8ff", "AlAsSb spacer": "#63e6be",
              "Ti": "#868e96", "Pt": "#495057", "Au": "#fab005"}
    for name, lo, hi in zip(names, edges[:-1], edges[1:]):
        ax.axvspan(lo / 1000, hi / 1000, color=colors[name], alpha=0.35, lw=0)
    ax.plot(z / 1000, e2, color="#c92a2a", lw=1.2)
    ax.set_xlim(-0.3, edges[-1] / 1000 + 0.1)
    ax.set_xlabel("Depth from the substrate side (µm)")
    ax.set_ylabel(r"$|E/E_0|^2$")
    ax.set_title(f"Standing wave at the {wl0 / 1000:.3f} µm resonance (light enters from the left)")
    save(fig, "field_profile.png")

    wl = np.linspace(2600, 3600, 501)
    spacers = np.linspace(200, 800, 241)
    base = {k: v for k, v in best_params.items() if k != "spacer"}
    grid = np.array([tiptau_dbr(spacer=s, **base).solve(wl)["R"] for s in spacers])
    angles = np.linspace(0, 70, 141)
    amap = np.array([best.solve(wl, a)["R"] for a in angles])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, y, data, label in [(ax[0], spacers, grid, "Spacer thickness (nm)"),
                              (ax[1], angles, amap, "Incidence angle in air (deg)")]:
        mesh = a.pcolormesh(wl / 1000, y, data, cmap="magma", shading="auto", vmin=0, vmax=1)
        a.set_xlabel("Wavelength (µm)")
        a.set_ylabel(label)
        a.grid(False)
    ax[0].axhline(best_params["spacer"], color="white", ls="--", lw=0.8)
    ax[0].set_title("Cavity mode vs. spacer")
    ax[1].set_title("Angular dispersion")
    fig.colorbar(mesh, ax=ax, label="Reflectance")
    save(fig, "design_maps.png")
    return {"resonance_um": wl0 / 1000, "peak_field_intensity": float(e2.max()),
            "absorption_share": shares, "reflectance": float(res["R"][res0])}


def metal_survey():
    wl = np.linspace(2500, 12000, 600)
    sub = Substrate("GaSb", semiconductor("GaSb"))
    out = {}
    fig, ax = plt.subplots(figsize=(11, 4))
    cmap = plt.get_cmap("tab20")
    for i, name in enumerate(METALS):
        # 200 nm film, light incident from inside GaSb
        n = np.array([sub.index(wl), metal(name)(wl), np.ones_like(wl, complex)])
        r = coherent(n, [200.0], wl)["R"]
        out[name] = {"mean_R_2.5_12um": float(r.mean()),
                     "R_at_4um": float(np.interp(4000, wl, r))}
        ax.plot(wl / 1000, r, label=name, color=cmap(i), lw=1.3)
    ax.set_xlabel("Wavelength (µm)")
    ax.set_ylabel("Reflectance seen from GaSb")
    ax.set_title("Which metal makes the best back mirror? (200 nm film)")
    ax.legend(ncol=6, frameon=False, fontsize=8)
    save(fig, "metal_survey.png")
    return out


def period_sweep():
    wl = np.linspace(2400, 4000, 1601)
    out = {}
    for periods in (2, 4, 8, 12, 20):
        stack = Stack([Layer("GaSb", semiconductor("GaSb"), 201.0),
                       Layer("AlAsSb", semiconductor("AlAsSb"), 239.0)] * periods,
                      Substrate("GaSb", semiconductor("GaSb")))
        r = stack.solve(wl)["R"]
        out[periods] = float(r.max())
    return out


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    results = {"cross_check_vs_tmm": cross_check()}
    results["measured"], model = measured()
    best_params = results["measured"]["fit"]["params"]
    results["resonance"] = interpret(model)
    results["metal_survey"] = metal_survey()
    results["dbr_peak_R_vs_periods"] = period_sweep()
    (ROOT / "validation" / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=1))
