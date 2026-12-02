# Main results

Global metrics concatenate all residues. AUPR is average precision; precision, recall and F1 use the profile cutoff.
The main benchmark has 592 proteins, 269026 residues and 2410 positive residues.

| Profile | AUPR | AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| main_table | 0.7433187296 | 0.9800926966 | 0.7680339463 | 0.6759336100 | 0.7190465681 |
| without_tmalign | 0.7010595594 | 0.9761443222 | 0.7350764677 | 0.6182572614 | 0.6716249718 |
| plot_analysis | 0.7488908168 | 0.9800981904 | 0.7458464302 | 0.6892116183 | 0.7164114729 |
| homology30 | 0.6950077790 | 0.9789527422 | 0.6584564860 | 0.6655601660 | 0.6619892695 |
| homology40 | 0.8237923962 | 0.9873776368 | 0.8318267816 | 0.7275234418 | 0.7761867399 |

Machine-readable results: `results/verified_profiles.csv` and `.json`.
Main-table metrics: `results/main_table_metrics.json`.

## Candidate prioritization

Top-k uses the plot-analysis profile (model weight 0.64), with per-protein metric means.

| k | Mean precision | Mean recall | Mean F1 |
| --- | ---: | ---: | ---: |
| 1 | 0.8666 | 0.3362 | 0.4412 |
| 3 | 0.6813 | 0.6585 | 0.6060 |
| 5 | 0.5264 | 0.7673 | 0.5644 |
| 10 | 0.3233 | 0.8586 | 0.4290 |

## Reproduction

Main-table probabilities are included for evaluation against the released labels. Fresh inference requires the feature arrays described in FEATURES.md.
Use the named profile for each result: main_table and plot_analysis have different fusion weights and classification thresholds.

## Paper result tables

| File | Contents |
| --- | --- |
| `results/main_comparison.csv` | Main benchmark comparison |
| `results/pooling_inputs.csv` | Fixed-model pooling-input comparisons |
| `results/neff_groups.csv` | Effective MSA depth groups |
| `results/structure_reference_controls.csv` | Structural-reference selection and availability |

Pooling comparisons zero omitted Q/M/W blocks before the original LayerNorm. Neff ranges are rounded display values. Structural subset rows contain means and sample standard deviations across three reference-pool draws; all use the same checkpoint.
