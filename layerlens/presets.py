"""Ready-made samples."""
from .materials import constant, metal, semiconductor, silica
from .stack import Layer, Stack, Substrate


def dbr(periods=12, d_gasb=201.0, d_alassb=239.0):
    pair = [Layer("GaSb", semiconductor("GaSb"), d_gasb),
            Layer("AlAsSb", semiconductor("AlAsSb"), d_alassb)]
    return pair * periods


def tiptau_dbr(ti=100.0, pt=100.0, au=100.0, scale=1.0, alpha_10um=0.0,
               alpha_power=2.0, periods=12,
                spacer=239.0):
    """Au/Pt/Ti mirror on a GaSb/AlAsSb DBR, measured through the GaSb substrate."""
    films = [Layer("Au", metal("Au"), au), Layer("Pt", metal("Pt"), pt),
             Layer("Ti", metal("Ti"), ti),
             Layer("AlAsSb spacer", semiconductor("AlAsSb"), spacer)]
    films += dbr(periods, 201.0 * scale, 239.0 * scale)
    sub = Substrate("GaSb", semiconductor("GaSb"), 500.0, alpha_10um, alpha_power)
    return Stack(films, sub, thick_substrate=True, backside=True)


def bragg_mirror(periods=12):
    return Stack(dbr(periods), Substrate("GaSb", semiconductor("GaSb")))


def antireflection(design_nm=1550.0):
    n_glass = silica()(design_nm)[0].real
    n_film = n_glass ** 0.5
    return Stack([Layer("ideal AR film", constant(n_film), design_nm / (4 * n_film))],
                 Substrate("SiO2", silica()))


PRESETS = {"Ti/Pt/Au-backed DBR (measured sample)": tiptau_dbr,
           "GaSb/AlAsSb Bragg mirror": bragg_mirror,
           "Quarter-wave antireflection coating": antireflection}
