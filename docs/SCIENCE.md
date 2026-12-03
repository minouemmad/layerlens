# Models, validation and limits

## Solver
Recursive (Airy) transfer-matrix method, s and p polarisation, complex index `N = n + ik`.
Power is computed from the Poynting flux, so `R + T + sum(layer absorption) = 1`.
Thick substrates are treated incoherently: interface *intensities* are summed with the
single-pass transmission `exp(-alpha d / cos θ)`.

## Materials
| Material | Model | Where it applies |
|---|---|---|
| Ag Al Au Be Cr Cu Ni Pd Pt Ti W | Lorentz-Drude, Rakić et al., *Appl. Opt.* 37, 5271 (1998) | roughly 0.25–6 µm for Au; up to 12 µm or more for Pt, Al. Longer wavelengths are extrapolation. |
| GaSb, AlGaSb | Sellmeier, Ferrini et al., *J. Appl. Phys.* 84, 4517 (1998) | below the band gap |
| AlAsSb (lattice-matched) | Sellmeier, coefficients carried over from v1; **source not re-verified** | below the band gap |
| GaAs, AlGaAs | Adachi, *J. Appl. Phys.* 58, R1 (1985) | below the gap; no phonon term, so about 3% high near 10 µm |
| SiO₂ | Malitson (1965) | 0.21–6.7 µm |

## Validation (`validation/results.json`)
* Closed forms: Fresnel, Brewster, total internal reflection, quarter-wave mirror, thick slab.
* 5,000 random stacks against the independent [`tmm`](https://github.com/sbyrnes321/tmm) package: max |ΔR|, |ΔT| ≈ 4×10⁻¹⁵.
* Measurement (2.5–12 µm, 6,568 points):

| Model | RMSE in R |
|---|---|
| Design values (239 nm spacer) | 0.166 |
| Calibrated, 5 parameters | 0.036 |
| Calibrated on 2.5–7 µm, scored on unseen 7–12 µm | 0.053 |

Calibrated values: DBR thickness scale 0.990, spacer 492 nm, Ti 0.6 nm,
substrate absorption 1.85 cm⁻¹ × (λ/10 µm)^0.56, assuming a 500 µm substrate.

## How to read those numbers
* The 7–12 µm holdout shares the same sample and measurement; it is not an independent device.
* The 492 nm spacer is **inferred from the spectrum**, not measured. Check it against growth records or cross-section imaging.
* Ti thickness is poorly constrained (0.6 ± 1.2 nm). It may be thinner or intermixed, or the bulk Ti constants may not describe the film.
* Quoted standard errors assume independent residuals; spectral points are correlated, so true uncertainties are larger.
* The largest misfit is the depth of the 3.1 µm resonance (model 0.65, measured about 0.54).
* The model drifts high beyond about 10 µm; Au constants are extrapolated there and doping profiles are ignored.

## Not modelled
Roughness, interdiffusion, thickness gradients, anisotropy, doping-dependent index of
epilayers, above-gap absorption in semiconductors, finite beam divergence.
