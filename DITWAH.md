# Part 3 · Case study: Cyclone Ditwah flood map from Sentinel-1 (Sri Lanka, November 2025)

Cyclone Ditwah made landfall on 28 November 2025 and caused some of Sri Lanka's worst flooding in decades. Clouds hid
the ground from optical satellites, so this case study maps the flood with **Sentinel-1 radar** over the lower
**Kelani** and **Kalu Ganga** floodplains, using the radar-only models trained in the main benchmark.

- Between 2025-11-14 and 2025-12-02, the TerraFM (radar) model mapped **89 km²** of new flood water inside the analysed part of the box (2,761 km²); the Otsu threshold mapped 56 km².
- Against the reference flood extent, the TerraFM (radar) map had IoU 0.28 (precision 0.58, recall 0.35); Otsu had IoU 0.18. The highest agreement came from TerraFM (radar) (IoU 0.28).
- The first version of this analysis counted the open sea as flood and masked out most of the floodplain. Fixing both changed the TerraFM (radar) map from 208 km² at IoU 0.15 to 89 km² at IoU 0.28 (table below).
- Most of the new flood water was on tree cover (51 km², 3.1% of that land cover in the analysed area).

![Ditwah flood map](figures/ditwah_flood_map.png)

**Table 1. New flood water by method** (analysed area only: radar and land-cover data present, at most
15 m above the nearest stream; permanent water excluded).

| method | analysed_km2 | water_before_km2 | water_during_km2 | new_flood_km2 | reference_flood_in_area_km2 | vs_reference_iou | vs_reference_precision | vs_reference_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TerraFM (radar) | 2761 | 270.1 | 565.0 | 88.9 | 149.9 | 0.279 | 0.585 | 0.347 |
| TerraFM (radar+optical, run without optical) | 2761 | 659.6 | 717.1 | 73.3 | 149.9 | 0.264 | 0.636 | 0.311 |
| U-Net (radar) | 2761 | 33.5 | 301.2 | 59.0 | 149.9 | 0.222 | 0.643 | 0.253 |
| Otsu threshold (VV) | 2761 | 710.3 | 734.4 | 56.0 | 149.9 | 0.179 | 0.559 | 0.209 |

![Area by method](figures/ditwah_area_by_method.png)

**Table 2. What each fix changed (TerraFM (radar)).**

| setting | analysed_km2 | water_before_km2 | water_during_km2 | new_flood_km2 | reference_flood_in_area_km2 | vs_reference_iou | vs_reference_precision | vs_reference_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 1: slope ≤ 5°, no sea mask, no dB shift | 2105 | 181.9 | 358.8 | 207.7 | 110.1 | 0.154 | 0.204 | 0.384 |
| + HAND and WorldCover masks | 2761 | 195.1 | 391.7 | 85.7 | 149.9 | 0.276 | 0.595 | 0.34 |
| + 1 dB shift to sigma0 level (final) | 2761 | 270.1 | 565.0 | 88.9 | 149.9 | 0.279 | 0.585 | 0.347 |

![Analysis masks](figures/ditwah_masks.png)

**Table 3. New flood water by land cover (TerraFM (radar), ESA WorldCover 2021).**

| land_cover | analysed_km2 | new_flood_km2 | share_flooded |
| --- | --- | --- | --- |
| Tree cover | 1617 | 50.9 | 3.1% |
| Cropland | 127 | 25.2 | 19.9% |
| Grassland | 63 | 7.2 | 11.4% |
| Built-up | 239 | 3.4 | 1.4% |
| Herbaceous wetland | 9 | 1.4 | 16.2% |
| Bare / sparse vegetation | 8 | 0.7 | 9.0% |
| Shrubland | 3 | 0.1 | 3.0% |

## Method

- **Area:** lon 79.82–80.4° E, lat 6.45–7.15° N, at 10 m (UTM 44N).
- **Images:** Sentinel-1 radiometrically terrain-corrected backscatter (Microsoft Planetary Computer, `sentinel-1-rtc`),
  converted to dB: a pre-flood scene on 2025-11-14 and a flood scene on 2025-12-02, from the same orbit.
  The terrain-corrected values (gamma0) are lowered by 1 dB to approximate the sigma0 values the models were trained on.
- **Models:** the TerraFM and U-Net radar models from the Sen1Floods11 benchmark, applied with overlapping
  224-pixel tiles. The radar+optical TerraFM model trained with modality dropout is run without its optical branch,
  which is exactly the cloud-covered situation it was trained for.
- **Baseline:** Otsu threshold on VV backscatter, fitted on each scene.
- **New flood water** = water during the flood that was not water before and is not permanent water in ESA WorldCover.
- **Analysed area:** pixels with radar and land-cover data and at most 15 m above the nearest stream
  (HAND, from the Copernicus 30 m DEM with `pysheds`).
- **Reference:** UNOSAT multisensor flood extent FL20251128LKA (images 26 November – 2 December 2025; attributes: Sentinel-2, "new water / water increase", not field-validated).
- **Output:** `results/ditwah_flood_extent_2025-12-02.tif` (0 dry, 1 permanent water, 2 new flood water, 255 excluded).

## Caveats

- The 1 dB shift from gamma0 to sigma0 is an approximation for flat ground at a mid-swath incidence angle.
- Radar misses water under dense vegetation and in built-up areas, where buildings scatter the signal back.
- The reference comes from other images and dates (mostly optical, so it misses cloud-covered areas), and it is
  not field-validated. Agreement with it shows consistency, not accuracy.
- A single flood image shows one moment; the flood peaked at different times in different places.

## Reproduce

Run `notebooks/2_ditwah_flood_map.ipynb` on Kaggle with the output of `notebooks/1_sen1floods11_terrafm.ipynb`
added as an input (for the checkpoints) and, optionally, the UNOSAT flood extent added as a dataset.
The Sentinel-1, DEM and WorldCover layers are read from Microsoft Planetary Computer; no account is needed.
