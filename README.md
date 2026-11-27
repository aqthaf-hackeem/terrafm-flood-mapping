# TerraFM for flood mapping: from a benchmark to Cyclone Ditwah

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![Runs on Kaggle](https://img.shields.io/badge/runs%20on-Kaggle%20GPU-20BEFF)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

How well does a multisensor Earth-observation foundation model map flood water, what does it need when clouds hide
the optical image, and does it hold up on a real disaster? This repository adapts **TerraFM**
(Danish et al., ICLR 2026), MBZUAI's Sentinel-1/Sentinel-2 foundation model, to flood mapping in three linked
experiments, each compared with a U-Net trained from scratch and run with three random seeds.

![Cyclone Ditwah flood map from Sentinel-1](figures/ditwah_flood_map.png)
*Cyclone Ditwah, lower Kelani and Kalu Ganga floodplains, Sri Lanka: Sentinel-1 radar before (14 Nov 2025) and
during (2 Dec 2025) the flood, the TerraFM radar model's new-flood map, and UNOSAT's flood extent for comparison.*

## Results at a glance

| Part | Question | Headline result |
| --- | --- | --- |
| **1. [Sen1Floods11](SEN1FLOODS11.md)** | How good is TerraFM for flood segmentation, and how much does it rely on the optical image? | With radar + optical input, frozen TerraFM reached 82.0% test water IoU against 83.3% for a U-Net, but **78.0% vs 73.7% on Bolivia**, a country never seen in training. **Modality dropout** kept 65.0% with the optical image removed (38.0% without it). |
| **2. [Kuro Siwo](KUROSIWO.md)** | Does a pre-flood image help separate flood from permanent water? | Adding the pre-flood image raised frozen TerraFM from **68.5% to 80.6% mIoU** (flood IoU 64.9% → 77.7%). A U-Net given the same inputs scored within one point. |
| **3. [Cyclone Ditwah](DITWAH.md)** | Does it work on a real event? | **89 km² of new flood water** mapped in a 5,000 km² box; agreement with UNOSAT's extent **IoU 0.28** (Otsu threshold: 0.18). The first run counted the sea as flood (IoU 0.15); the diagnosis and fixes are documented. |

Means over 3 seeds; the full tables with standard deviations are in each part's page.

## What I learned

1. **A foundation model is not automatically better in distribution.** On a small, well-labelled benchmark a
   U-Net trained from scratch matched TerraFM. TerraFM's advantage appeared out of distribution (Bolivia) and in
   efficiency: 7.9 M trainable parameters against 24.5 M.
2. **A missing sensor has to be trained for.** The radar + optical model fell from 82.0% to 38.0% when the
   optical image was removed; randomly dropping a sensor during training (modality dropout) fixed most of that.
3. **Time mattered more than the encoder.** A second date added about 12 mIoU points on Kuro Siwo; swapping
   TerraFM for a U-Net changed the score by less than one.
4. **Label scarcity did not favour the foundation model here.** With 10% of the labels, frozen TerraFM scored
   70.5% against 82.1% for the U-Net, the opposite of what I expected.
5. **A benchmark score does not transfer to a real scene by itself.** On Ditwah, the open sea, a slope mask built
   from a surface model (trees and buildings included) and a 1 dB radiometric mismatch (sigma0 vs gamma0) each
   distorted the map. Checking it pixel by pixel against UNOSAT found all three.

![Before/after examples on Kuro Siwo](figures/kurosiwo_examples.png)
*Kuro Siwo test samples: with the flood image only, TerraFM confuses flood with permanent water (row 1); the
before/after model separates them.*

## Repository layout

```
terrafm-flood-mapping/
├── README.md                  this page
├── SEN1FLOODS11.md            Part 1: modality, fine-tuning, missing-optical and label-efficiency tests
├── KUROSIWO.md                Part 2: before/after change detection
├── DITWAH.md                  Part 3: Cyclone Ditwah case study
├── notebooks/
│   ├── 1_sen1floods11_terrafm.ipynb
│   ├── 2_ditwah_flood_map.ipynb
│   └── 3_kurosiwo_change_ditwah.ipynb
├── figures/                   all figures used on these pages
├── results/                   per-run and summary CSVs, run configs, flood-map GeoTIFFs
├── scripts/make_figures.py    redraws the bar and line charts from results/ (python scripts/make_figures.py .)
├── requirements.txt
└── LICENSE
```

The GeoTIFFs in `results/` open in QGIS or ArcGIS (0 = dry, 1 = permanent water, 2 = new flood water,
255 = excluded).

## Reproduce

Everything runs on a free Kaggle GPU (T4 or P100, Internet on). Data and TerraFM weights download automatically;
the TerraFM code is pinned to commit `e245c34`.

| Notebook | Needs | Training time in this run |
| --- | --- | --- |
| `1_sen1floods11_terrafm.ipynb` | GPU | about 7.4 GPU hours (42 runs) |
| `2_ditwah_flood_map.ipynb` | Notebook 1 output as an input; UNOSAT extent (optional) | inference only |
| `3_kurosiwo_change_ditwah.ipynb` | GPU; UNOSAT extent (optional) | about 7.9 GPU hours (19 runs) |

Each notebook is resumable (finished runs are skipped) and writes its own tables, figures and Markdown page.
To run locally instead, `pip install -r requirements.txt` and set `WORKDIR`.

## Limitations

- Sen1Floods11 is small (252 training chips), so one or two IoU points can be seed noise; read the standard deviations.
- The missing-optical test uses synthetic clouds; real cloud shadow and haze are harder.
- One fixed training recipe for every model; no hyperparameter search.
- UNOSAT's Ditwah extent is mostly optical and not field-validated, so agreement with it shows consistency,
  not accuracy.
- The models use no rainfall, terrain or river network. HAND enters only as a mask.

## Next steps

Extend TerraFM from image pairs to irregular radar–optical time series, and constrain the predicted water extent
with rainfall and the catchment water balance, so the model learns how flood water moves, not only what it looks
like.

## Data, models and acknowledgements

- **TerraFM**: Danish, M. S., Munir, M. A., Shah, S. R. A., Khan, M. H., Anwer, R. M., Laaksonen, J., Khan, F. S.,
  & Khan, S. (2026). TerraFM: A scalable foundation model for unified multisensor Earth observation. *ICLR 2026*.
  Code: [mbzuai-oryx/TerraFM](https://github.com/mbzuai-oryx/TerraFM); weights:
  [MBZUAI/TerraFM](https://huggingface.co/MBZUAI/TerraFM).
- **Sen1Floods11**: Bonafilia, D., Tellman, B., Anderson, T., & Issenberg, E. (2020). *CVPR Workshops*.
- **Kuro Siwo**: Bountos, N. I., et al. (2024). *NeurIPS Datasets and Benchmarks*; used through
  **Copernicus-Bench** Flood-S1 (Wang, Y., et al., 2025, *ICCV*).
- **PANGAEA** benchmark: Marsocci, V., et al. (2024).
- **Cyclone Ditwah layers**: Sentinel-1 RTC, Copernicus DEM GLO-30 and ESA WorldCover 2021 via
  [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/); contains modified Copernicus Sentinel
  data (2025). Reference: UNOSAT/UNITAR flood extent FL20251128LKA (not redistributed here).

## Author

**Zafar Aqthaf** · Graduate Research Assistant, Department of Civil Engineering, University of Moratuwa, Sri Lanka ·
[Google Scholar](https://scholar.google.com/citations?user=T3iXfpgAAAAJ) ·
[LinkedIn](https://www.linkedin.com/in/aqthafhackeem) · [ORCID](https://orcid.org/0009-0001-4044-2896)

My background is physics-informed deep learning for streamflow and flood prediction; this project is my first
step into computer vision for Earth observation.
