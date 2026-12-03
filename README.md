# LayerLens

**See where the light goes.** An interpretable optics simulator for metal / semiconductor
thin-film stacks: reflectance, transmittance, absorption **layer by layer**, and the field
inside the device, checked against a real mid-infrared measurement.

![Model vs measurement](docs/figures/measured_vs_model.png)

| 5,000 random stacks vs. `tmm` | Measured device, 2.5–12 µm | Unseen 7–12 µm band |
|:---:|:---:|:---:|
| agreement to **4×10⁻¹⁵** | RMSE **0.036** (from 0.166) | RMSE **0.053** |

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py
```
Pick a sample, edit the layer table, and the plots update. Upload your own spectrum to
compare, or fit a layer thickness to it.

On a remote cluster, run the app inside a compute job and forward port 8501 over SSH.

### Or from Python
```python
import numpy as np
from layerlens import Layer, Stack, Substrate, metal, semiconductor

stack = Stack([Layer("Au", metal("Au"), 100)], Substrate("GaSb", semiconductor("GaSb")))
result = stack.solve(np.linspace(2500, 12000, 500))   # wavelengths in nm
result["R"], result["A"], result["layer_A"]
```

## Layout
```
app.py           web interface
layerlens/       solver, materials, stacks, fitting
validation/      regenerates every figure and number here
tests/           physics and UI tests
data/            measured spectra
docs/SCIENCE.md  models, assumptions, limitations
references/      source n,k scripts (refractiveindex.info)
```

```bash
pytest tests
python -m validation.run_validation
```

Read [the models and their limits](docs/SCIENCE.md) before relying on a number.

## License
[MIT](LICENSE)
