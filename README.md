# DualEvo

Data, pretrained models and inference code for **Improving Enzyme Catalytic
Residue Prediction by Leveraging Complementary Evolutionary Information from
Sequences and Structures**.

DualEvo combines a residue graph encoder, three MSA representations and
structure-based annotation transfer. This repository provides the original
publication network, three verified checkpoints, fixed inference profiles,
benchmark sequences and residue labels, structural-reference inputs, and
the principal reproducible results.

## Installation

Use Python 3.10. The original numerical verification used PyTorch 2.1.0,
NumPy 1.23.5 and scikit-learn 1.2.2. Install a PyTorch build suitable for your
hardware; the original GPU build used CUDA 11.8.

```bash
pip install -r requirements.txt
```

## Recalculate the released predictions

The saved main-table predictions allow all five metrics to be recalculated
without a GPU, feature extraction or network access:

```bash
mkdir -p outputs
python -m dualevo.evaluate \
  --prediction-run results/main_table_predictions \
  --labels data/main/query_labels.json \
  --output outputs/main_table_metrics.json
```

The expected AUPR, AUC, precision, recall and F1 are respectively
**0.7433187296, 0.9800926966, 0.7680339463, 0.6759336100 and 0.7190465681**
on 592 proteins and 269,026 residues. See [RESULTS.md](RESULTS.md).
Recalculating saved predictions does not run the neural network.

## Run the pretrained model

Inference requires the sequence/structure/MSA feature files described in
[FEATURES.md](FEATURES.md). Large feature arrays are external inputs and are
not included in this repository. The benchmark sequences, labels, reference
IDs, TM-score matrix and eligible residue mappings are included.

```bash
python -m dualevo.predict \
  --profile main_table \
  --ids data/main/query_ids.txt \
  --feature-root /path/to/features \
  --tm-results data/main/structure/tm_results.npz \
  --mappings-dir data/main/structure/mappings \
  --reference-labels data/main/reference_labels.json \
  --output outputs/main_table \
  --device cuda

python -m dualevo.evaluate \
  --prediction-run outputs/main_table \
  --labels data/main/query_labels.json \
  --output outputs/fresh_main_table_metrics.json
```

Use `--device cpu` for CPU inference. Evaluation reads the classification
threshold from `run.json`.

The main profile fixes the neural-model weight at 0.8, the structural cutoff
at 0.8, and the classification threshold at **0.20071260631084442**. Preserve
the full threshold precision when reproducing the published rounded values.
These settings correspond to the released main-table profile.

Prediction uses `alpha * p_model + (1-alpha) * p_structure`. At residues with
no mapped reference, `p_structure=0`, so the main profile returns
`0.8 * p_model` at those positions.

## Profiles and layout

| Profile | Model | Structural refinement | Data |
| --- | --- | --- | --- |
| `main_table` | GTM with Q/M/W MSA inputs | Yes, model weight 0.8 | `data/main` |
| `plot_analysis` | Same checkpoint | Yes, model weight 0.64 | `data/main` |
| `without_tmalign` | Same checkpoint | No | `data/main` |
| `homology30` | Basic GTM without MSA | No | `data/main` |
| `homology40` | Basic GTM without MSA | No | `data/homology40` |

For `plot_analysis`, `--top-k 3` also writes the top three candidate sites.
Top-k selection does not alter probabilities or threshold-based predictions.
Nonstructural profiles do not require the three structural-reference arguments.

```text
configs/       Fixed checkpoint and inference settings
data/          Benchmark sequences, labels, ID lists and structural inputs
dualevo/       Original model, inference, input loading and fixed-cutoff evaluation
weights/       Three verified publication checkpoints
results/       Principal numerical results and main-table predictions
scripts/       Released-artifact verification
```

See [DATA.md](DATA.md) for annotation scope and reference-pool definitions,
[WEIGHTS.md](WEIGHTS.md) for checkpoint-to-result mapping, and
[RESULTS.md](RESULTS.md) for the supported reproduction scope. File hashes are
listed in `SHA256SUMS`. To check the packaged data, weights, predictions and
structural priors without training:

```bash
python scripts/verify_release.py
```

Database attribution is provided in [DATA.md](DATA.md). Contact the authors
for code and model licensing terms.
