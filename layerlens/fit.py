"""Calibrate a few physical parameters against a measured reflectance spectrum."""
import numpy as np
from scipy.optimize import least_squares


def load_spectrum(source, lo_um=None, hi_um=None):
    """Two-column file (wavelength in um, reflectance 0-1 or percent) -> sorted arrays."""
    data = np.genfromtxt(source, delimiter=",")
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("expected two comma-separated columns: wavelength_um, reflectance")
    data = data[np.all(np.isfinite(data[:, :2]), axis=1)]
    data = data[np.argsort(data[:, 0])]
    wl, r = data[:, 0], data[:, 1]
    if len(wl) == 0:
        raise ValueError("no numeric rows found")
    if np.median(r) > 1.5:
        r = r / 100
    keep = (wl >= (lo_um or wl[0])) & (wl <= (hi_um or wl[-1]))
    return wl[keep], r[keep]


def fit(build, names, start, bounds, wl_um, measured, angle_deg=0.0, window=None):
    """Least-squares fit of build(**params) to data inside `window` = (lo, hi) um."""
    use = np.ones(len(wl_um), bool) if window is None else \
        (wl_um >= window[0]) & (wl_um <= window[1])

    def residual(values):
        stack = build(**dict(zip(names, values)))
        return stack.solve(wl_um[use] * 1000, angle_deg)["R"] - measured[use]

    lower, upper = zip(*bounds)
    sol = least_squares(residual, start, bounds=(lower, upper),
                        x_scale=np.subtract(upper, lower), loss="soft_l1", f_scale=0.05)
    dof = max(len(sol.fun) - len(sol.x), 1)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * (sol.fun @ sol.fun) / dof
    return {"params": dict(zip(names, map(float, sol.x))),
            "stderr": dict(zip(names, map(float, np.sqrt(np.diag(cov))))),
            "rmse": float(np.sqrt(np.mean(sol.fun ** 2)))}


def rmse(stack, wl_um, measured, window=None, angle_deg=0.0):
    use = np.ones(len(wl_um), bool) if window is None else \
        (wl_um >= window[0]) & (wl_um <= window[1])
    diff = stack.solve(wl_um[use] * 1000, angle_deg)["R"] - measured[use]
    return float(np.sqrt(np.mean(diff ** 2)))
