"""Physics checks against closed-form results and an independent solver."""
import numpy as np
import pytest

from layerlens import Layer, Stack, Substrate, coherent, constant, metal, semiconductor
from layerlens.materials import METALS
from layerlens.presets import tiptau_dbr

WL = np.linspace(2500.0, 12000.0, 40)


def random_stack(rng, layers):
    n = [1.0] + [rng.uniform(1.3, 4) + 1j * rng.choice([0, rng.uniform(0, 3)])
                 for _ in range(layers)] + [rng.uniform(1.3, 4)]
    return np.array(n, complex), rng.uniform(5, 800, layers)


def test_fresnel_interface():
    res = coherent([[1.0], [1.5]], [], 1000.0)
    assert res["R"][0] == pytest.approx(0.04)
    assert res["T"][0] == pytest.approx(0.96)


def test_brewster_angle():
    res = coherent([[1.0], [1.5]], [], 1000.0, np.arctan(1.5), "p")
    assert res["R"][0] < 1e-20


def test_total_internal_reflection():
    res = coherent([[1.5], [1.0]], [], 1000.0, np.deg2rad(60), "s")
    assert res["R"][0] == pytest.approx(1)
    assert res["T"][0] == pytest.approx(0, abs=1e-12)


def test_quarter_wave_mirror():
    nh, nl, ns, periods, wl0 = 3.8, 3.1, 3.8, 6, 3000.0
    n = [1.0] + [nh, nl] * periods + [ns]
    d = [wl0 / (4 * nh), wl0 / (4 * nl)] * periods
    y = (nh / nl) ** (2 * periods) * ns
    res = coherent(np.array(n)[:, None], d, wl0)
    assert res["R"][0] == pytest.approx(((1 - y) / (1 + y)) ** 2)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_energy_conservation(pol):
    rng = np.random.default_rng(1)
    for _ in range(200):
        n, d = random_stack(rng, rng.integers(1, 8))
        res = coherent(np.repeat(n[:, None], 40, 1), d, WL, rng.uniform(0, 1.4), pol)
        assert np.all(res["layer_A"] > -1e-9)
        np.testing.assert_allclose(res["layer_A"].sum(0), res["A"], atol=1e-9)
        assert np.all((res["R"] >= 0) & (res["T"] >= -1e-12) & (res["A"] >= -1e-9))


@pytest.mark.parametrize("pol", ["s", "p"])
def test_matches_independent_package(pol):
    tmm = pytest.importorskip("tmm")
    rng = np.random.default_rng(2)
    for _ in range(100):
        n, d = random_stack(rng, rng.integers(1, 6))
        angle, wl = rng.uniform(0, 1.3), rng.uniform(500, 12000)
        ours = coherent(n[:, None], d, wl, angle, pol)
        ref = tmm.coh_tmm(pol, list(n), [np.inf, *d, np.inf], angle, wl)
        assert ours["R"][0] == pytest.approx(ref["R"], abs=1e-9)
        assert ours["T"][0] == pytest.approx(ref["T"], abs=1e-9)


@pytest.mark.parametrize("name", METALS)
def test_every_metal_is_passive_and_opaque_when_thick(name):
    index = metal(name)(WL)
    assert np.all(index.imag > 0)
    res = Stack([Layer(name, metal(name), 2000.0)]).solve(WL)
    assert np.all(res["T"] < 1e-6) and np.all((res["R"] > 0) & (res["R"] < 1))


def test_thick_lossless_slab():
    slab = Stack([], Substrate("glass", constant(1.5), 500.0), thick_substrate=True)
    assert slab.solve(WL)["R"] == pytest.approx(2 * 0.04 / 1.04)


@pytest.mark.parametrize("backside", [True, False])
def test_thick_substrate_energy_budget(backside):
    stack = tiptau_dbr(ti=20, pt=10, au=15, alpha_10um=15)
    stack.backside = backside
    res = stack.solve(WL, 30)
    assert np.all(res["T"] >= 0) and np.all(res["A"] >= -1e-9)
    # absorption not in the films is in the substrate, so it cannot be negative
    assert np.all(res["A"] - res["layer_A"].sum(0) >= -1e-9)
    stack.substrate.alpha_10um = 0
    clear = stack.solve(WL, 30)
    np.testing.assert_allclose(clear["layer_A"].sum(0), clear["A"], atol=1e-9)


def test_field_is_continuous_for_s_polarisation():
    z, e2, edges = tiptau_dbr().field(4000.0)
    for edge in edges:
        values = e2[np.isclose(z, edge)]
        np.testing.assert_allclose(values, values[0], rtol=1e-8)


def test_semiconductor_limits():
    # Adachi's long-wave limit. It omits phonons, so it sits ~3% above measured GaAs at 10 um.
    assert semiconductor("GaAs")(1e6)[0].real ** 2 == pytest.approx(
        6.3 * 0.25 * (1 + 0.5 * (1.425 / 1.765) ** 1.5) + 9.4, rel=1e-4)
    assert semiconductor("GaSb")(3000.0)[0].real == pytest.approx(3.85, abs=0.05)
    with pytest.raises(ValueError):
        semiconductor("GaAs")(500.0)
