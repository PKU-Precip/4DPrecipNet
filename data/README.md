# Data

## fig1_data.npz

Full-disk 3DPrecipNet inference output for the Typhoon Matmo case
(2025-10-04 07:15 UTC), stored in the native FY-4B disk coordinate system.

| key | shape | unit | notes |
|-----|-------|------|-------|
| `goat_crop` | (2748, 2748) | mm h⁻¹ | surface precipitation rate |
| `volume`    | (2748, 2748, 72) | mm h⁻¹ | 3-D precipitation profile, 0–18 km @ 250 m |

`goat_crop` is identical to `volume[:, :, 0]`.

The reproduction script (`reproduce_fig2_surface.py`) handles
disk-to-latlon reprojection and crops to the target region
(110–120° E, 13.4–23.4° N → 200 × 200 pixels at 0.05° spacing).

For other regions or arbitrary cross-sections, load the volume
and slice it yourself:

```python
import numpy as np
d = np.load("fig1_data.npz")
vol = d["volume"]              # (2748, 2748, 72)

# horizontal slice at ~5 km:
precip_5km = vol[:, :, 20]

# vertical cross-section through row 1400:
xsect = vol[1400, :, :]        # (2748, 72)
```

## Fig1_Surface_Reference.{pdf,png}

Expected output of `reproduce_fig2_surface.py` for visual comparison.

## background.jpg

FY-4B AGRI true-colour composite, cropped to the target region.

## Provenance

- Model output generated from FY-4B AGRI L2 TBB (9 IR ch., 4 km).
- PMR reference: original FY-3G PMR L2 Ku-band HDF in `assets/`.
- Both originate from official CMA satellite products.
  Raw FY-4B input files available via [NSMC](https://satellite.nsmc.org.cn/).
