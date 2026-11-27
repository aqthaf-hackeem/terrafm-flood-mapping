# Part 1 · TerraFM for flood mapping: modality, fine-tuning, missing-optical and label-efficiency tests on Sen1Floods11

How well does a multisensor Earth-observation foundation model map flood water, and how much does it rely on the
optical image that clouds hide during most floods? This repository benchmarks **TerraFM** (Danish et al., ICLR 2026)
against a U-Net trained from scratch on the hand-labelled **Sen1Floods11** dataset (Bonafilia et al., 2020).

## Key findings

- With radar and optical inputs, a **frozen** TerraFM encoder with a light decoder reached a test water IoU of 82.0%, lower than a U-Net trained from scratch (83.3%), while training only 7.9 M parameters.
- Full fine-tuning improved test water IoU (83.2% against 82.0% for the frozen encoder).
- On Bolivia, a country never seen in training, water IoU was 78.0% for frozen TerraFM and 73.7% for the U-Net.
- With radar alone (the realistic case under cloud), test water IoU was 65.8% for frozen TerraFM and 66.1% for the U-Net.
- When the optical image was removed, the radar+optical TerraFM model fell from 82.0% to 38.0%; the same model trained with modality dropout scored 65.0% without optical data (and 80.7% with it).
- With only 10% of the training chips labelled, frozen TerraFM reached 70.5% and the U-Net 82.1%.

Values are means ± standard deviations over 3 training seeds. Water IoU is pooled over all labelled pixels of a split.

## Results

**Table 1. Flood-water segmentation (water IoU and mean IoU, %).** Test = official test split; Bolivia = a country
held out from training.

| Model | Trainable params | Test water IoU | Test mIoU | Bolivia water IoU | Bolivia mIoU |
| --- | --- | --- | --- | --- | --- |
| U-Net (scratch), S1 | 24.4 M | 66.1 ± 1.0 | 80.3 ± 0.6 | 56.4 ± 9.8 | 73.7 ± 5.7 |
| U-Net (scratch), S2 | 24.5 M | 82.8 ± 0.3 | 90.2 ± 0.2 | 77.6 ± 2.8 | 86.7 ± 1.6 |
| U-Net (scratch), S1+S2 | 24.5 M | 83.3 ± 0.3 | 90.4 ± 0.1 | 73.7 ± 1.1 | 84.4 ± 0.7 |
| TerraFM frozen, S1 | 7.9 M | 65.8 ± 2.0 | 80.2 ± 1.1 | 48.1 ± 7.2 | 68.9 ± 4.1 |
| TerraFM frozen, S2 | 7.9 M | 82.3 ± 1.0 | 89.8 ± 0.6 | 80.0 ± 0.7 | 88.0 ± 0.4 |
| TerraFM frozen, S1+S2 | 7.9 M | 82.0 ± 0.6 | 89.6 ± 0.4 | 78.0 ± 0.6 | 86.8 ± 0.3 |
| TerraFM frozen, S1+S2, modality dropout | 7.9 M | 80.7 ± 0.9 | 88.9 ± 0.5 | 79.8 ± 0.5 | 87.9 ± 0.3 |
| TerraFM fine-tuned, S1+S2 | 120.9 M | 83.2 ± 1.0 | 90.4 ± 0.6 | 80.0 ± 0.3 | 88.0 ± 0.2 |

![Main comparison](figures/fig1_main_comparison.png)

**Table 2. Missing optical data (test water IoU, %).** `50% cloud cover` hides about half of every Sentinel-2 image
under synthetic cloud blobs; `No optical image` removes Sentinel-2 entirely. Radar-only models are shown for reference.

| Model | Optical available | 50% cloud cover | No optical image |
| --- | --- | --- | --- |
| U-Net (scratch), S1+S2 | 83.3 ± 0.3 | 47.0 ± 6.3 | 14.8 ± 12.1 |
| TerraFM frozen, S1+S2 | 82.0 ± 0.6 | 50.3 ± 3.4 | 38.0 ± 1.1 |
| TerraFM frozen, S1+S2, modality dropout | 80.7 ± 0.9 | 52.5 ± 5.1 | 65.0 ± 1.8 |
| TerraFM fine-tuned, S1+S2 | 83.2 ± 1.0 | 44.7 ± 4.0 | 25.7 ± 0.8 |
| U-Net (scratch), S1 (reference) | – | – | 66.1 ± 1.0 |
| TerraFM frozen, S1 (reference) | – | – | 65.8 ± 2.0 |

![Missing optical data](figures/fig2_missing_optical.png)

**Table 3. Label efficiency (test water IoU, %)** when only part of the training chips are labelled.

| Model | 10% labels | 25% labels | 50% labels | 100% labels |
| --- | --- | --- | --- | --- |
| U-Net (scratch), S1+S2 | 82.1 ± 2.4 | 83.1 ± 1.8 | 82.8 ± 0.3 | 83.3 ± 0.3 |
| TerraFM frozen, S1+S2 | 70.5 ± 3.0 | 81.0 ± 1.0 | 80.7 ± 1.4 | 82.0 ± 0.6 |

![Label efficiency](figures/fig3_label_efficiency.png)

![Example predictions](figures/fig4_examples.png)

*Example test chips (seed-0 models). One test chip, Paraguay_34417, has a water label but blank radar and optical
previews (no valid imagery); it stays in the scores for every model but is not shown here.*

## Method

- **Data:** 446 hand-labelled 512 × 512 chips from 11 flood events (Sentinel-1 VV/VH in dB, Sentinel-2 Level-1C),
  official train / validation / test splits, and Bolivia as a held-out country.
- **Inputs:** Sentinel-2 band B10 is dropped to match TerraFM's 12 bands. Every model uses TerraFM's published
  pretraining normalisation, so all models see identical inputs.
- **TerraFM:** TerraFM-Base (ViT-B/16) with its modality-specific patch embeddings. Features from blocks 4, 6, 8 and
  12 feed a four-level FPN-style decoder. Radar and optical features are fused by a masked mean, so a model can run
  when one modality is missing. *Modality dropout* removes one modality at random (probability 0.5) during training.
- **Baseline:** U-Net with a ResNet-34 encoder trained from scratch, with modalities stacked as input channels.
- **Training:** random 224 × 224 crops with flips and rotations, cross-entropy + Dice loss, AdamW with cosine schedule,
  mixed precision; 60 / 30 / 20 epochs of
  1008 crops for U-Net / frozen / fine-tuned models. The checkpoint with the best validation
  water IoU is evaluated with overlapping 224-pixel tiles over each full chip.

## Limitations

- Sen1Floods11 is small (252 training chips), so differences of one or two IoU points are within seed-to-seed noise.
- Clouds in the missing-optical test are synthetic; real cloud shadows and haze are harder.
- No hyperparameter search was done for any model; all use one fixed recipe.
- Single-date segmentation only: the models do not use time series, rainfall or terrain.

## Case study: Cyclone Ditwah

A Sentinel-1 flood map of Cyclone Ditwah (Sri Lanka, November 2025) made with the radar models from this benchmark
is in [DITWAH.md](DITWAH.md); the before/after (change-detection) extension on Kuro Siwo is in [KUROSIWO.md](KUROSIWO.md).

## Reproduce

Open `notebooks/1_sen1floods11_terrafm.ipynb` on Kaggle (GPU, Internet on) and run all cells; then run
`notebooks/2_ditwah_flood_map.ipynb` with the first notebook's output added as an input. Data and TerraFM weights download
automatically. Training took about 7.4 GPU hours in this run (Kaggle).

## Acknowledgements and references

- Danish, M. S., et al. (2026). TerraFM: A scalable foundation model for unified multisensor Earth observation. ICLR 2026.
  Code and weights: https://github.com/mbzuai-oryx/TerraFM (MIT License).
- Bonafilia, D., Tellman, B., Anderson, T., & Issenberg, E. (2020). Sen1Floods11: A georeferenced dataset to train and
  test deep learning flood algorithms for Sentinel-1. CVPR Workshops.
- Marsocci, V., et al. (2024). PANGAEA: A global and inclusive benchmark for geospatial foundation models.
