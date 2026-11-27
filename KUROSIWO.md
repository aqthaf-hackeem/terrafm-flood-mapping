# Part 2 · Before and after: TerraFM for flood change detection (Kuro Siwo)

A single radar image cannot tell flood water from water that is always there. This experiment gives TerraFM a
pre-flood and a flood image of the same place and trains it to label **no water**, **permanent water** and
**flood**, on Copernicus-Bench **Flood-S1** (3,000 / 1,000 / 1,000 samples of Kuro Siwo, 224 x 224 pixels,
Sentinel-1 VV/VH).

## Key findings

- Adding the pre-flood image to a frozen TerraFM changed test mIoU from 68.5% (flood image only) to 80.6%; flood IoU went from 64.9% to 77.7% and permanent-water IoU from 44.1% to 67.5%.
- Keeping both images next to their difference gave mIoU 80.6%, higher than the difference alone (the Copernicus-Bench protocol, 78.2%).
- A second pre-flood image improved mIoU (81.2% against 80.6%).
- Full fine-tuning improved mIoU (81.6% against 80.6% frozen; one seed).
- The U-Net trained from scratch reached 80.6% with both dates and 67.7% with the flood image only.

Values are means ± standard deviations over 3 training seeds (fine-tuning: one seed). Scores are pooled over all labelled test pixels; mIoU averages the three classes.

**Table. Test scores (%).**

| Model | Trainable params | Seeds | mIoU | Flood IoU | Permanent-water IoU | No-water IoU | All-water IoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net (scratch), flood image only | 24.4 M | 3 | 67.7 ± 0.2 | 63.7 ± 0.6 | 43.0 ± 0.2 | 96.4 ± 0.0 | 79.4 ± 0.2 |
| U-Net (scratch), before + flood | 24.4 M | 3 | 80.6 ± 0.4 | 77.9 ± 0.3 | 67.1 ± 0.8 | 96.7 ± 0.0 | 81.3 ± 0.1 |
| TerraFM frozen, flood image only | 7.9 M | 3 | 68.5 ± 0.3 | 64.9 ± 0.4 | 44.1 ± 0.9 | 96.5 ± 0.0 | 79.6 ± 0.0 |
| TerraFM frozen, before + flood, difference | 7.9 M | 3 | 78.2 ± 0.2 | 74.8 ± 0.2 | 63.8 ± 0.5 | 96.2 ± 0.0 | 78.0 ± 0.1 |
| TerraFM frozen, before + flood, difference + both | 15.0 M | 3 | 80.6 ± 0.1 | 77.7 ± 0.1 | 67.5 ± 0.3 | 96.6 ± 0.0 | 80.4 ± 0.1 |
| TerraFM frozen, 2 before + flood, difference + both | 15.0 M | 3 | 81.2 ± 0.1 | 78.4 ± 0.0 | 68.6 ± 0.3 | 96.6 ± 0.0 | 80.7 ± 0.1 |
| TerraFM fine-tuned, before + flood, difference + both | 128.0 M | 1 | 81.6 | 79.1 | 68.9 | 96.8 | 81.6 |

![Comparison](figures/kurosiwo_comparison.png)

![Examples](figures/kurosiwo_examples.png)

## Cyclone Ditwah with the before/after model

The best before/after TerraFM model on validation (TerraFM fine-tuned, before + flood, difference + both) was applied to the same Sentinel-1
images of Cyclone Ditwah (2025-11-14 and 2025-12-02) and the same analysed area as the Ditwah case study
(HAND ≤ 15 m, ESA WorldCover permanent water excluded). The Planetary Computer images were
speckle-filtered (Lee, 5 x 5) and shifted by -3.8 dB (VV) and -3.6 dB (VH) so that
dry land matches the training data.

| method | new_flood_km2 | model_permanent_water_km2 | agrees_with_worldcover_water | vs_reference_iou | vs_reference_precision | vs_reference_recall |
| --- | --- | --- | --- | --- | --- | --- |
| TerraFM frozen, flood image only | 93.6 | 55.8 | 0.069 | 0.3 | 0.601 | 0.375 |
| TerraFM fine-tuned, before + flood, difference + both | 74.3 | 420.5 | 0.579 | 0.291 | 0.68 | 0.337 |
| U-Net (scratch), before + flood | 113.1 | 693.6 | 0.969 | 0.311 | 0.552 | 0.416 |
| TerraFM fine-tuned, before + flood, difference + both (no speckle filter or brightness match) | 76.9 | 155.5 | 0.208 | 0.272 | 0.631 | 0.324 |
| Otsu threshold (VV), before vs flood | 44.8 | nan | nan | 0.18 | 0.661 | 0.198 |

![Ditwah map with the before/after model](figures/kurosiwo_ditwah_map.png)

## Method

- **Data:** Copernicus-Bench Flood-S1 (Wang et al., 2025), built from Kuro Siwo (Bountos et al., 2024): two
  pre-flood images (`SL2`, `SL1`) and one flood image (`MS1`) per sample, labels 0 = no water, 1 = permanent water,
  2 = flood. Radar converted to dB (from linear power) and normalised with
  TerraFM's Sentinel-1 statistics.
- **TerraFM change model:** each date is encoded separately by TerraFM-Base (radar stem); features from blocks 4,
  6, 8 and 12 are combined per depth: flood image only; difference (flood − pre-flood, the Copernicus-Bench
  protocol); or pre-flood, flood and difference concatenated and reduced by a learned 1 x 1 convolution. Two
  pre-flood images are averaged in feature space. A four-level FPN-style decoder predicts the three classes.
- **Baseline:** U-Net (ResNet-34) trained from scratch with the dates stacked as channels.
- **Training:** random 90° rotations and flips, cross-entropy + Dice on the two water classes, AdamW with cosine
  schedule; 50 / 30 / 12 epochs for U-Net /
  frozen / fine-tuned models; the checkpoint with the best validation mIoU is tested.

## Limitations

- Copernicus-Bench reports Flood-S1 with a UPerNet decoder and a learning-rate search; this experiment uses one
  fixed recipe, so its numbers are comparable in spirit, not identical in protocol.
- Kuro Siwo's radar is speckle-filtered GRD from SNAP; the Ditwah images are terrain-corrected (RTC). The filter
  and brightness match reduce, but do not remove, that difference.
- The Ditwah reference (UNOSAT) is mostly optical and not field-validated: agreement shows consistency, not accuracy.

## Reproduce

Run `notebooks/3_kurosiwo_change_ditwah.ipynb` on Kaggle (GPU, Internet on). It downloads Copernicus-Bench Flood-S1
(pinned, SHA-256 checked) and the TerraFM weights itself; training took about 7.9 GPU hours in this run.
Add the UNOSAT flood extent as a dataset to score the Ditwah map.

## References

- Bountos, N. I., et al. (2024). Kuro Siwo: 33 billion m² under the water. NeurIPS Datasets and Benchmarks.
- Wang, Y., et al. (2025). Towards a unified Copernicus foundation model for Earth vision (Copernicus-Bench). ICCV.
- Danish, M. S., et al. (2026). TerraFM: A scalable foundation model for unified multisensor Earth observation. ICLR.
