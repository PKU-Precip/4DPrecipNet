# 3DPrecipNet

**3-D Precipitation Estimation from Geostationary Satellite Imagery**

This repository provides the network architecture, pre-computed
full-disk 3-D precipitation outputs, and reproduction scripts for
3DPrecipNet — a deep learning framework that estimates three-dimensional
(horizontal + vertical) precipitation fields from
geostationary satellite brightness temperature imagery.

We release the **complete 3-D precipitation volume**
(2748 × 2748 × 72, FY-4B full-disk coordinates) so that any geographic
region or arbitrary vertical cross-section can be independently
verified by the community.

---

## Quick start

```bash
# create a clean environment
conda create -n 3dprecipnet python=3.10 -y
conda activate 3dprecipnet

# clone and install
git clone https://github.com/PKU-Precip/3DPrecipNet.git
cd 3DPrecipNet
pip install -r requirements.txt

# reproduce Fig. 2(a)
python reproduce_fig2_surface.py
```

Output: `output/Fig2_Surface_Comparison.{pdf,png}`

Compare against `data/Fig1_Surface_Reference.{pdf,png}`.

---

## Repository layout

```
3DPrecipNet/
├── reproduce_fig2_surface.py      ← run this to get Fig. 2(a)
├── extract_pmr.py                 ← HDF → npz extraction (see below)
├── model/
│   ├── __init__.py
│   └── architecture.py            ← network definition
├── data/
│   ├── fig1_data.npz              ← full-disk 3-D output (see below)
│   ├── background.jpg             ← FY-4B true-colour crop
│   ├── Fig1_Surface_Reference.pdf
│   ├── Fig1_Surface_Reference.png
│   └── README.md
├── assets/
│   └── pmr_matmo.npz              ← PMR surface precipitation (extracted from L2 HDF)
├── output/                        ← generated figures land here
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Data

### `data/fig1_data.npz`

| key | shape | dtype | description |
|-----|-------|-------|-------------|
| `goat_crop` | (2748, 2748) | float32 | surface precipitation rate (mm h⁻¹), FY-4B disk coordinates |
| `volume`    | (2748, 2748, 72) | float32 | full 3-D precipitation profile, 72 levels × 250 m (0–18 km) |

These arrays are the direct inference output of 3DPrecipNet in the
native FY-4B disk coordinate system.  The reproduction script handles
reprojection to lat/lon and crops to the target region automatically.

**For other regions or custom cross-sections**, load the volume
yourself and extract whatever slice you need:

```python
import numpy as np
d = np.load("data/fig1_data.npz")
vol = d["volume"]           # (2748, 2748, 72)

# horizontal slice at ~5 km altitude:
layer_5km = vol[:, :, 20]

# vertical cross-section through row 1400:
xsect = vol[1400, :, :]     # (2748, 72)
```

The disk-to-latlon projection is documented in the reproduction script
(`_angles` and `_remap_surface`).

### `assets/pmr_matmo.npz`

Extracted fields from the FY-3G PMR Level-2 Ku-band product
(`FY3G_PMR--_ORBA_L2_KuR_MLT_NUL_20251004_0703_5000M_V0.HDF`):

| key | shape | dtype | description |
|-----|-------|-------|-------------|
| `latitude`  | (3892, 59, 2) | float32 | pixel corner latitudes |
| `longitude` | (3892, 59, 2) | float32 | pixel corner longitudes |
| `precipRateNearSurface` | (3892, 59) | float32 | surface precipitation rate (mm h⁻¹) |

The original L2 HDF file (~552 MB) is available from the
[NSMC Data Service](https://satellite.nsmc.org.cn/) (FY-3G PMR L2,
orbit 20251004_0703).  If you need additional PMR variables (e.g.
3-D reflectivity or attenuation), download the full HDF and read it
with `h5py`.

#### Rebuilding from the original HDF

If you want to regenerate `pmr_matmo.npz` from the original L2 product:

```bash
pip install h5py numpy
python extract_pmr.py FY3G_PMR--_ORBA_L2_KuR_MLT_NUL_20251004_0703_5000M_V0.HDF assets/pmr_matmo.npz
```

This extracts only the three fields needed for figure reproduction
(lat, lon, surface precipitation) and compresses them from ~552 MB
to ~3 MB.

---

## Case study

**Typhoon Matmo, 2025-10-04 07:15 UTC**

- Input: FY-4B AGRI 9-channel brightness temperature, 4 km
- Reference: FY-3G PMR Ku-band precipitation radar, 5 km
- Region: 110°–120° E, 13.4°–23.4° N

`reproduce_fig2_surface.py` recreates the surface comparison panel
(Fig. 2a).  The full 3-D volume in the npz file enables independent
reproduction of vertical cross-sections (Fig. 2b) and along-track
profiles (Fig. 2c) — crop any region you like and draw your own
figures to compare with the PMR reference.

---

## What is included

| item | status | notes |
|------|--------|-------|
| Network architecture | public | `model/architecture.py` |
| Full-disk 3-D output | public | `data/fig1_data.npz` (2748 × 2748 × 72) |
| PMR reference | public | `assets/pmr_matmo.npz` (key fields from L2 HDF) |
| Plotting script (Fig. 2a) | public | `reproduce_fig2_surface.py` |
| Model weights | public | GitHub Release v1.0 (`3dprecipnet_weights.pth`) |
| Training code & losses | on request | see below |
| Raw FY-4B satellite input | not distributed | available from [NSMC](https://satellite.nsmc.org.cn/) |
| Pre-processing pipeline | not distributed | |

We are committed to openness in the interest of advancing the
community.  Model weights and training details can be made
available for legitimate research purposes — please contact
**ziqma@pku.edu.cn** with a brief description of your use case.

---


## Model weights

The production checkpoint used for all results in the paper (and for the
pre-computed volume in `data/fig1_data.npz`) is published as a GitHub Release
asset: **`3dprecipnet_weights.pth`**
(MD5 `e59b99b2bfa3d6d82a6ee59924666222`, 873 MB - full training state; use
`model_state_dict` for inference):

```python
import torch
from model.architecture import ThreeDPrecipNet, ModelConfig

ckpt = torch.load("3dprecipnet_weights.pth", map_location="cpu")
state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
model = ThreeDPrecipNet(ModelConfig())
model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=False)
model.eval()
```

Training hyperparameters are documented in the paper (Table S1); the adopted
thermodynamic-constraint weight is lambda_pwv = 5.

## Architecture

3DPrecipNet is an encoder–decoder with a physically anchored global bottleneck:

- **Input projection**: brightness temperature + static geo-information → 128-ch feature map
- **Thermodynamic encoder**: 3 stages of down-sampling with 3D-precipitation blocks (128 → 256 → 512 → 1024)
- **Physically anchored global bottleneck**: global self-attention (16 heads) at the coarsest resolution
- **Kinematics-driven decoder**: 3 stages of up-sampling with feature fusion (1024 → 512 → 256 → 128)
- **Value head** × **Prob head** → final precipitation (72 levels × 250 m)
- **PWV head**: auxiliary precipitable vapor water prediction from bottleneck features

See `model/architecture.py` for the full PyTorch definition.

---

## Citation

If you find this work useful, please cite this repository for now:

```
@misc{3dprecipnet2025,
  title  = {3DPrecipNet: 3-D Precipitation Estimation from Geostationary Satellite Imagery},
  year   = {2026},
  url    = {https://github.com/PKU-Precip/3DPrecipNet}
}
```

A formal citation (with DOI and venue) will be provided once the
accompanying paper is published.  For questions or collaboration,
contact **ziqma@pku.edu.cn**.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

The code and pre-computed outputs in this repository are released
under the above license.  Model weights and training configurations
are available upon reasonable request (see above).
