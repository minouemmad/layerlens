"""Optical constants. Every material is a function wl_nm -> complex n + ik."""
import json
from pathlib import Path

import numpy as np

EV_NM = 1239.841984          # photon energy (eV) = EV_NM / wavelength (nm)
_LD = json.loads(Path(__file__).with_name("rakic_ld.json").read_text())
METALS = sorted(_LD)
SEMICONDUCTORS = ["GaSb", "AlGaSb", "AlAsSb", "GaAs", "AlGaAs"]


def constant(n, k=0.0):
    return lambda wl: np.full(np.shape(np.atleast_1d(wl)), n + 1j * k, complex)


def drude(f0, wp, gamma):
    """Free-electron metal; wp and gamma in eV."""
    def index(wl):
        w = EV_NM / np.atleast_1d(np.asarray(wl, float))
        return np.sqrt(1 - f0 * wp ** 2 / (w * (w + 1j * gamma)))
    return index


def metal(name):
    """Lorentz-Drude model of Rakic et al., Appl. Opt. 37, 5271 (1998)."""
    if name not in _LD:
        raise ValueError(f"unknown metal {name!r}; choose from {METALS}")
    p = _LD[name]

    def index(wl):
        w = EV_NM / np.atleast_1d(np.asarray(wl, float))
        wp2 = p["wp"] ** 2
        eps = 1 - p["f"][0] * wp2 / (w * (w + 1j * p["gamma"][0]))
        for f, g, w0 in zip(p["f"][1:], p["gamma"][1:], p["w0"][1:]):
            eps = eps + f * wp2 / (w0 ** 2 - w ** 2 - 1j * w * g)
        return np.sqrt(eps)
    return index


def _sellmeier(a, b, c_um, gap_ev, label):
    def index(wl):
        wl = np.atleast_1d(np.asarray(wl, float))
        if np.any(EV_NM / wl >= gap_ev):
            raise ValueError(f"{label}: model is only valid below the {gap_ev:.2f} eV gap "
                             f"(wavelength > {EV_NM / gap_ev:.0f} nm)")
        um2 = (wl / 1000) ** 2
        return np.sqrt(a + b * um2 / (um2 - c_um ** 2)).astype(complex)
    return index


def _adachi_algaas(x):
    """Adachi, J. Appl. Phys. 58, R1 (1985): AlxGa1-xAs below the gap."""
    e0 = 1.425 + 1.155 * x + 0.37 * x ** 2
    e0so = 1.765 + 1.115 * x + 0.37 * x ** 2
    gap = 1.424 + 1.247 * x if x <= 0.45 else 1.9 + 0.125 * x + 0.143 * x ** 2

    def index(wl):
        ev = EV_NM / np.atleast_1d(np.asarray(wl, float))
        if np.any(ev >= gap):
            raise ValueError(f"AlGaAs(x={x}): model is only valid below the {gap:.2f} eV gap")

        def f(chi):
            return (2 - np.sqrt(1 + chi) - np.sqrt(1 - chi)) / chi ** 2
        n2 = (6.3 + 19.0 * x) * (f(ev / e0) + 0.5 * (e0 / e0so) ** 1.5 * f(ev / e0so)) \
            + 9.4 - 10.2 * x
        return np.sqrt(n2).astype(complex)
    return index


def semiconductor(name, x=0.0):
    """Undoped, below-gap dispersion. `x` is the Al fraction of AlGaSb / AlGaAs."""
    if not 0 <= x <= 1:
        raise ValueError("Al fraction must lie between 0 and 1")
    if name in ("GaSb", "AlGaSb"):
        x = 0.0 if name == "GaSb" else x
        # Ferrini et al., J. Appl. Phys. 84, 4517 (1998)
        return _sellmeier(14.07 - 4.80 * x - 0.66 * x * x,
                          0.458 - 0.099 * x + 1.258 * x * x,
                          1.486 - 2.308 * x + 1.973 * x * x,
                          0.727 + 1.247 * x if x < 0.4 else 1.2, name)
    if name == "AlAsSb":
        # lattice-matched to GaSb; coefficients carried over from LayerLens v1
        return _sellmeier(8.82, 0.79, 0.589, 1.6, name)
    if name in ("GaAs", "AlGaAs"):
        return _adachi_algaas(0.0 if name == "GaAs" else x)
    raise ValueError(f"unknown semiconductor {name!r}; choose from {SEMICONDUCTORS}")


def silica():
    """Fused SiO2, Malitson (1965); transparent range 0.21-6.7 um."""
    terms = [(0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161)]

    def index(wl):
        um = np.atleast_1d(np.asarray(wl, float)) / 1000
        if np.any((um < 0.21) | (um > 6.7)):
            raise ValueError("SiO2 model is only valid from 0.21 to 6.7 um")
        return np.sqrt(1 + sum(b * um ** 2 / (um ** 2 - c ** 2) for b, c in terms)).astype(complex)
    return index
