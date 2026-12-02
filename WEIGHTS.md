# Pretrained weights

| File | Network | Supported result |
| --- | --- | --- |
| `weights/dualevo_main.ckpt` | Original GTM64 with 2304-dimensional MSA branch | Main table, plot-analysis profile, without-TM-align ablation |
| `weights/gtm_homology30.ckpt` | Original GTM64 without MSA | Basic-GTM 30% identity point |
| `weights/gtm_homology40.ckpt` | Original GTM64 without MSA | Basic-GTM 40% identity point |

SHA256 values are fixed in the corresponding `configs/*.json` and
`weights/manifest.json`. Inference verifies these hashes and loads weights
strictly into `dualevo.model.GTM`.

The full model projects graph inputs 1166→64 and MSA inputs 2304→512→64.
Two original four-head neighbor-attention layers operate on the graph branch;
graph 64 and MSA 64 vectors are concatenated and passed to a linear classifier.
