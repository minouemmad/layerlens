"""Vectorised transfer-matrix solver (recursive Airy form).

Conventions: fields vary as exp(-i w t); complex index N = n + ik with k >= 0;
wavelengths and thicknesses share one length unit (nm everywhere in LayerLens).
The recursion only ever uses decaying exponentials, so optically thick metal
layers do not overflow.
"""
import numpy as np


def _solve(n, d, wl, angle, pol):
    """n: (layers, wavelengths) complex; d: thicknesses of the inner layers."""
    if pol not in ("s", "p"):
        raise ValueError("pol must be 's' or 'p'")
    if np.any(np.abs(n[0].imag) > 1e-12):
        raise ValueError("the incident medium must be non-absorbing")
    k0 = 2 * np.pi / wl
    sin_term = n[0] * np.sin(angle)
    kz = np.sqrt(n ** 2 - sin_term ** 2 + 0j)
    # pick the branch that decays (or propagates) forward
    kz = np.where((kz.imag < 0) | ((kz.imag == 0) & (kz.real < 0)), -kz, kz) * k0
    ni, nj, ki, kj = n[:-1], n[1:], kz[:-1], kz[1:]
    if pol == "s":
        den = ki + kj
        r, t = (ki - kj) / den, 2 * ki / den
    else:
        den = nj ** 2 * ki + ni ** 2 * kj
        r, t = (nj ** 2 * ki - ni ** 2 * kj) / den, 2 * ni * nj * ki / den

    num = len(n)
    phase = np.ones_like(n)
    phase[1:-1] = np.exp(1j * kz[1:-1] * np.asarray(d, float)[:, None])
    # gamma[j]: backward/forward amplitude ratio just inside the TOP of layer j+1
    # seen from interface j (effective reflection of everything below it)
    gamma = np.empty_like(r)
    gamma[-1] = r[-1]
    for j in range(num - 3, -1, -1):
        below = gamma[j + 1] * phase[j + 1] ** 2
        gamma[j] = (r[j] + below) / (1 + r[j] * below)
    # forward (a) and backward (b) amplitudes at the top of every layer
    a = np.zeros_like(n)
    b = np.zeros_like(n)
    a[0], b[0] = 1.0, gamma[0]
    incoming = np.ones_like(n[0])          # forward wave reaching interface j
    for j in range(num - 1):
        below = gamma[j + 1] * phase[j + 1] ** 2 if j < num - 2 else 0
        a[j + 1] = incoming * t[j] / (1 + r[j] * below)
        if j < num - 2:
            b[j + 1] = a[j + 1] * gamma[j + 1] * phase[j + 1] ** 2
            incoming = a[j + 1] * phase[j + 1]
    return kz, k0, a, b, phase


def _flux(n_j, cos_j, forward, backward, n0, cos0, pol):
    """Normal Poynting flux relative to the incident wave."""
    if pol == "s":
        value = n_j * cos_j * np.conj(forward + backward) * (forward - backward)
        return value.real / (n0 * cos0).real
    value = n_j * np.conj(cos_j) * (forward + backward) * np.conj(forward - backward)
    return value.real / (n0 * np.conj(cos0)).real


def coherent(n, d, wl, angle=0.0, pol="s"):
    """Fully coherent response of ambient | films | exit medium.

    Returns a dict with R, T, A (arrays over wavelength) and `layer_A` of shape
    (films, wavelengths): the fraction of incident power absorbed in each film.
    """
    wl = np.atleast_1d(np.asarray(wl, float))
    n = np.asarray(n, complex)
    kz, k0, a, b, phase = _solve(n, d, wl, angle, pol)
    cos = kz / (n * k0)
    reflect = np.abs(b[0]) ** 2
    # net flux entering each medium j >= 1 at its top surface
    into = np.array([_flux(n[j], cos[j], a[j], b[j], n[0], cos[0], pol)
                     for j in range(1, len(n))])
    transmit = into[-1]
    layer_a = into[:-1] - into[1:]
    return {"R": reflect, "T": transmit, "A": 1 - reflect - transmit,
            "layer_A": layer_a, "r": b[0], "t": a[-1]}


def field_profile(n, d, wl, angle=0.0, pol="s", points_per_layer=200, pad=300.0):
    """|E(z)/E0|^2 through the stack at ONE wavelength. z = 0 is the first interface."""
    wl = np.atleast_1d(float(wl))
    n = np.asarray(n, complex).reshape(len(n), -1)
    kz, k0, a, b, phase = _solve(n, d, wl, angle, pol)
    edges = np.concatenate([[0.0], np.cumsum(d)])
    zs, intensity = [], []
    for j in range(len(n)):
        if j == 0:
            local = np.linspace(-pad, 0, points_per_layer)
            offset = 0.0
        elif j == len(n) - 1:
            local = np.linspace(0, pad, points_per_layer)
            offset = edges[-1]
        else:
            local = np.linspace(0, d[j - 1], points_per_layer)
            offset = edges[j - 1]
        fwd = a[j, 0] * np.exp(1j * kz[j, 0] * local)
        if j == len(n) - 1:
            bwd = np.zeros_like(fwd)
        else:
            bwd = b[j, 0] * np.exp(-1j * kz[j, 0] * local)
        if pol == "s":
            value = np.abs(fwd + bwd) ** 2
        else:
            cos = kz[j, 0] / (n[j, 0] * k0[0])
            sin = n[0, 0] * np.sin(angle) / n[j, 0]
            value = np.abs((fwd - bwd) * cos) ** 2 + np.abs((fwd + bwd) * sin) ** 2
        zs.append(local + offset)
        intensity.append(value)
    return np.concatenate(zs), np.concatenate(intensity), edges
