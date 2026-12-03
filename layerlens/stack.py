"""Describe a sample and get R, T, A from it."""
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .materials import constant
from .tmm import coherent, field_profile


@dataclass
class Layer:
    name: str
    index: Callable            # wl_nm -> complex n + ik
    thickness: float           # nm


@dataclass
class Substrate:
    """A thick (incoherent) substrate: interference inside it is averaged out."""
    name: str
    index: Callable
    thickness_um: float = 500.0
    alpha_10um: float = 0.0    # free-carrier absorption at 10 um, 1/cm
    alpha_power: float = 2.0   # alpha = alpha_10um * (wl / 10 um) ** alpha_power

    def alpha(self, wl):
        return self.alpha_10um * (wl / 1e4) ** self.alpha_power


@dataclass
class Stack:
    """Films are listed from the air-side surface down to the substrate."""
    films: List[Layer] = field(default_factory=list)
    substrate: Optional[Substrate] = None
    thick_substrate: bool = False   # False: semi-infinite substrate
    backside: bool = False          # True: light enters through the substrate

    def _media(self, wl):
        air = constant(1.0)(wl)
        n_sub = self.substrate.index(wl) if self.substrate else air
        films = [layer.index(wl) for layer in self.films]
        return air, films, n_sub, [layer.thickness for layer in self.films]

    def _one(self, wl, angle, pol):
        air, films, n_sub, d = self._media(wl)
        if self.substrate is None or not self.thick_substrate:
            if self.backside:
                if self.substrate is None:
                    return coherent([air] + films[::-1] + [air], d[::-1], wl, angle, pol)
                raise ValueError("backside illumination needs a thick (incoherent) substrate")
            return coherent([air] + films + [n_sub], d, wl, angle, pol)

        # incoherent substrate: combine intensities of the two coherent interfaces
        ns = n_sub.real.astype(complex)
        k = n_sub.imag + self.substrate.alpha(wl) * 1e-7 * wl / (4 * np.pi)
        inner = np.arcsin(np.sin(angle) / ns.real)
        cos_in = np.cos(inner)
        tau = np.exp(-4 * np.pi * k * self.substrate.thickness_um * 1000 / (wl * cos_in))

        def side(media, thick, start):
            out = {key: np.empty(len(wl)) for key in ("R", "T")}
            layers = np.empty((len(thick), len(wl)))
            if np.ptp(start) == 0:                        # same angle for all wavelengths
                res = coherent(media, thick, wl, start[0], pol)
                return res["R"], res["T"], res["layer_A"]
            for i in range(len(wl)):                      # dispersive internal angle
                res = coherent([m[i:i + 1] for m in media], thick, wl[i], start[i], pol)
                out["R"][i], out["T"][i] = res["R"][0], res["T"][0]
                layers[:, i] = res["layer_A"][:, 0]
            return out["R"], out["T"], layers

        zero = np.full(len(wl), angle)
        r_as, t_as, _ = side([air, ns], [], zero)                        # air -> substrate
        r_sa, t_sa, _ = side([ns, air], [], inner)                       # substrate -> air
        r_sf, t_sf, a_sf = side([ns] + films[::-1] + [air], d[::-1], inner)
        r_fs, t_fs, a_fs = side([air] + films + [ns], d, zero)           # air -> films -> sub
        if self.backside:            # air | substrate | films | air
            den = 1 - r_sa * r_sf * tau ** 2
            reflect = r_as + t_as * t_sa * r_sf * tau ** 2 / den
            transmit = t_as * tau * t_sf / den
            layer_a = (t_as * tau / den * a_sf)[::-1]
        else:                        # air | films | substrate | air
            den = 1 - r_sf * r_sa * tau ** 2
            reflect = r_fs + t_fs * t_sf * r_sa * tau ** 2 / den
            transmit = t_fs * tau * t_sa / den
            layer_a = a_fs + t_fs * tau ** 2 * r_sa / den * a_sf[::-1]
        return {"R": reflect, "T": transmit, "A": 1 - reflect - transmit, "layer_A": layer_a}

    def solve(self, wl, angle_deg=0.0, pol="unpolarized"):
        """R, T, A, and per-film absorption `layer_A` (ordered like `films`)."""
        wl = np.atleast_1d(np.asarray(wl, float))
        if not 0 <= angle_deg < 90:
            raise ValueError("angle must be in [0, 90) degrees")
        angle = np.deg2rad(angle_deg)
        pols = ("s", "p") if pol == "unpolarized" else (pol,)
        results = [self._one(wl, angle, p) for p in pols]
        keys = ("R", "T", "A", "layer_A")
        return {key: sum(res[key] for res in results) / len(results) for key in keys}

    def field(self, wl, angle_deg=0.0, pol="s"):
        """|E|^2 vs depth for the coherent film stack at one wavelength.

        Depth runs along the direction of propagation, from the first film hit.
        For a thick substrate with backside light, the wave starts inside it.
        """
        wl_arr = np.atleast_1d(float(wl))
        air, films, n_sub, d = self._media(wl_arr)
        angle = np.deg2rad(angle_deg)
        if self.backside and self.substrate is not None:
            ns = n_sub.real.astype(complex)
            angle = np.arcsin(np.sin(angle) / ns.real[0])
            media, d = [ns] + films[::-1] + [air], d[::-1]
        elif self.backside:
            media, d = [air] + films[::-1] + [air], d[::-1]
        else:
            media = [air] + films + [n_sub]
        return field_profile(media, d, wl, angle, pol)
