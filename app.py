"""LayerLens web UI:  streamlit run app.py"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from layerlens import Layer, Stack, Substrate, constant, metal, semiconductor, silica
from layerlens.fit import fit, load_spectrum, rmse
from layerlens.materials import METALS, SEMICONDUCTORS
from layerlens.presets import PRESETS

CUSTOM = "custom n,k"
DEMO = Path(__file__).parent / "data/measured/tiptau_dbr_reflectance.csv"
MATERIALS = METALS + SEMICONDUCTORS + ["SiO2", CUSTOM]
COLUMNS = ["material", "thickness_nm", "x_Al", "n", "k"]
# starting tables for each preset (air side first)
PAIR = [("GaSb", 201.0, 0.0, None, None), ("AlAsSb", 239.0, 0.0, None, None)]
TABLES = {
    list(PRESETS)[0]: {"rows": [("Au", 100.0, 0, None, None), ("Pt", 100.0, 0, None, None),
                                ("Ti", 0.6, 0, None, None), ("AlAsSb", 491.6, 0, None, None)],
                       "repeat": 12, "unit": [(m, d * 0.9901, x, n, k) for m, d, x, n, k in PAIR],
                       "sub": "GaSb", "thick": True, "back": True, "alpha": 1.85, "power": 0.56,
                       "range": (2.5, 12.0)},
    list(PRESETS)[1]: {"rows": [], "repeat": 12, "unit": PAIR, "sub": "GaSb", "thick": False,
                       "back": False, "alpha": 0.0, "power": 2.0, "range": (2.4, 5.0)},
    list(PRESETS)[2]: {"rows": [(CUSTOM, 322.0, 0, 1.201, 0.0)], "repeat": 0, "unit": [],
                       "sub": "SiO2", "thick": False, "back": False, "alpha": 0.0, "power": 2.0,
                       "range": (0.8, 3.0)},
}


def index_of(material, x_al=0.0, n=None, k=None):
    if material in METALS:
        return metal(material)
    if material in SEMICONDUCTORS:
        return semiconductor(material, float(x_al or 0))
    if material == "SiO2":
        return silica()
    if material == CUSTOM:
        if n is None or pd.isna(n):
            raise ValueError("a custom material needs a value for n")
        return constant(float(n), 0.0 if k is None or pd.isna(k) else float(k))
    raise ValueError("pick a material in every row")


def layers_from(table):
    layers = []
    for row in table.to_dict("records"):
        if pd.isna(row["thickness_nm"]) or row["thickness_nm"] <= 0:
            continue
        layers.append(Layer(row["material"],
                            index_of(row["material"], row["x_Al"], row["n"], row["k"]),
                            float(row["thickness_nm"])))
    return layers


def editor(rows, key):
    frame = pd.DataFrame(rows, columns=COLUMNS).astype(
        {"thickness_nm": float, "x_Al": float, "n": float, "k": float})
    return st.data_editor(
        frame, key=key, num_rows="dynamic", hide_index=True, use_container_width=True,
        column_config={
            "material": st.column_config.SelectboxColumn("material", options=MATERIALS, required=True),
            "thickness_nm": st.column_config.NumberColumn("d (nm)", min_value=0.0),
            "x_Al": st.column_config.NumberColumn("Al x", min_value=0.0, max_value=1.0),
        })


def line_figure(x, series, x_title, y_title, y_range=None):
    fig = go.Figure()
    for name, y, style in series:
        fig.add_trace(go.Scatter(x=x if style.get("x") is None else style.pop("x"), y=y,
                                 name=name, line={k: v for k, v in style.items() if k != "x"}))
    fig.update_layout(xaxis_title=x_title, yaxis_title=y_title, height=420,
                      margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08))
    if y_range:
        fig.update_yaxes(range=y_range)
    return fig


st.set_page_config(page_title="LayerLens", page_icon="🔬", layout="wide")
st.title("🔬 LayerLens")
st.caption("See where light goes in a thin-film stack: reflected, transmitted, or absorbed, and in which layer.")

with st.sidebar:
    preset = st.selectbox("1 · Start from a sample", list(PRESETS))
    p = TABLES[preset]
    st.markdown("**2 · Edit layers** (air side first)")
    top = editor(p["rows"], f"top-{preset}")
    st.markdown("Repeating unit (mirror), placed below the layers above")
    unit = editor(p["unit"], f"unit-{preset}")
    repeat = st.number_input("Repeats", 0, 60, p["repeat"], key=f"rep-{preset}")

    st.markdown("**3 · Substrate and light**")
    subs = ["GaSb", "GaAs", "SiO2"]
    sub_name = st.selectbox("Substrate", subs, index=subs.index(p["sub"]), key=f"sub-{preset}")
    thick = st.toggle("Thick substrate (no interference inside)", p["thick"], key=f"th-{preset}")
    thickness_um, alpha, power = 500.0, 0.0, 2.0
    back = False
    if thick:
        back = st.toggle("Light enters through the substrate", p["back"], key=f"bk-{preset}")
        thickness_um = st.number_input("Substrate thickness (µm)", 1.0, 5000.0, 500.0)
        alpha = st.number_input("Free-carrier absorption at 10 µm (1/cm)", 0.0, 500.0, p["alpha"],
                                key=f"al-{preset}")
        power = st.number_input("Absorption wavelength exponent", 0.0, 4.0, p["power"],
                                key=f"pw-{preset}")
    angle = st.slider("Incidence angle (deg)", 0, 85, 0)
    pol = st.radio("Polarisation", ["unpolarized", "s", "p"], horizontal=True)
    lo, hi = st.slider("Wavelength range (µm)", 0.4, 16.0, p["range"], 0.1, key=f"rg-{preset}")

try:
    films = layers_from(top) + layers_from(unit) * int(repeat)
    substrate = Substrate(sub_name, index_of(sub_name), thickness_um, alpha, power)
    stack = Stack(films, substrate, thick, back)
    wl = np.linspace(lo, hi, 1200)
    result = stack.solve(wl * 1000, angle, pol)
except ValueError as error:
    st.error(f"Cannot simulate this stack: {error}")
    st.stop()

spectrum_tab, where_tab, field_tab, data_tab = st.tabs(
    ["Spectrum", "Where is light absorbed?", "Field inside the stack", "Compare with data"])

with spectrum_tab:
    a, b, c = st.columns(3)
    a.metric("Mean reflectance", f"{result['R'].mean():.1%}")
    b.metric("Mean transmittance", f"{result['T'].mean():.1%}")
    c.metric("Mean absorptance", f"{result['A'].mean():.1%}")
    st.plotly_chart(line_figure(wl, [("R", result["R"], {}), ("T", result["T"], {}),
                                     ("A", result["A"], {})],
                                "Wavelength (µm)", "Fraction of incident power", [0, 1.02]),
                    use_container_width=True)
    csv = pd.DataFrame({"wavelength_um": wl, "R": result["R"], "T": result["T"], "A": result["A"]})
    st.download_button("Download CSV", csv.to_csv(index=False), "layerlens_spectrum.csv")

with where_tab:
    shares = {}
    for layer, absorbed in zip(films, result["layer_A"]):
        shares[layer.name] = shares.get(layer.name, 0) + absorbed
    shares["substrate"] = np.clip(result["A"] - result["layer_A"].sum(0), 0, None) \
        if thick else np.zeros_like(wl)
    fig = go.Figure()
    for name, values in shares.items():
        if np.max(values) > 1e-4:
            fig.add_trace(go.Scatter(x=wl, y=values, name=name, stackgroup="a"))
    fig.update_layout(xaxis_title="Wavelength (µm)", yaxis_title="Absorbed fraction", height=420,
                      margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Stacked contributions of each material. Repeated layers are summed.")

with field_tab:
    default = float(wl[np.argmax(result["A"])])
    at = st.slider("Wavelength (µm)", float(lo), float(hi), round(default, 3), 0.001, format="%.3f")
    z, e2, edges = stack.field(at * 1000, angle, "s" if pol == "unpolarized" else pol)
    fig = line_figure(z / 1000, [("|E/E0|²", e2, {"color": "#c92a2a"})],
                      "Depth along the light path (µm)", "|E/E0|²")
    for edge in edges:
        fig.add_vline(x=edge / 1000, line_width=0.5, line_color="#adb5bd")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Peaks that sit inside a lossy layer mean strong absorption there. "
               "Shows the film stack only (s-polarisation when 'unpolarized' is selected).")

with data_tab:
    upload = st.file_uploader("Two columns: wavelength (µm), reflectance (0–1 or %)", type=["csv", "txt"])
    use_demo = st.toggle("Use the bundled measurement", preset == list(PRESETS)[0])
    source = upload or (DEMO if use_demo else None)
    if source is None:
        st.info("Upload a spectrum or switch on the bundled measurement.")
    else:
        try:
            if upload:
                source = io.StringIO(upload.getvalue().decode("utf-8-sig"))
            data_wl, data_r = load_spectrum(source, lo, hi)
            if len(data_wl) < 10:
                raise ValueError("fewer than 10 data points inside the wavelength range")
            model = stack.solve(data_wl * 1000, angle, pol)["R"]
        except (ValueError, UnicodeDecodeError) as error:
            st.error(f"Could not compare: {error}")
        else:
            st.metric("RMSE (model − data)", f"{np.sqrt(np.mean((model - data_r) ** 2)):.4f}")
            st.plotly_chart(line_figure(data_wl, [("measured", data_r, {"color": "#111111"}),
                                                  ("model", model, {"color": "#d9480f"})],
                                        "Wavelength (µm)", "Reflectance", [0, 1.02]),
                            use_container_width=True)
            names = [f"{i + 1}. {row.material}" for i, row in enumerate(top.itertuples())
                     if row.thickness_nm and row.thickness_nm > 0]
            if names and st.checkbox("Fit one layer's thickness to this data"):
                pick = names.index(st.selectbox("Layer to fit", names, index=len(names) - 1))
                if st.button("Run fit"):
                    def build(d):
                        trial = list(films)
                        trial[pick] = Layer(films[pick].name, films[pick].index, d)
                        return Stack(trial, substrate, thick, back)
                    start = films[pick].thickness
                    step = max(len(data_wl) // 600, 1)
                    with st.spinner("Fitting…"):
                        out = fit(build, ["d"], [start], [(0.5 * start, 1.5 * start + 1)],
                                  data_wl[::step], data_r[::step], angle)
                    st.success(f"Best thickness: {out['params']['d']:.1f} nm "
                               f"(started at {start:.1f} nm). Local search, ±50%.")
