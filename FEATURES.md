# Input features

Prepare files at the following paths, aligned to the supplied query sequence:

```text
features/
  esmc_npy/ID.npy
  DSSP/ID_dssp.npy
  map/ID_dismap.npy
  MSA_Feature/
    Query/msa_ID.npz
    Mean/msa_ID.npz
    Weighted/msa_ID.npz
```

| Input | Required array for a sequence of length L |
| --- | --- |
| ESMC | `(L+2,1152)` including boundary tokens |
| DSSP | `(L,14)` |
| Residue distance matrix | `(L,L)` with finite, nonnegative distances |
| Each MSA NPZ | `emb` with shape `(L+1,768)` including the leading token |

Inference removes the two ESMC boundary rows and the first row of each MSA
array. The resulting three MSA arrays are concatenated in Query/Mean/Weighted
order, giving 2304 features per residue. ESMC and DSSP supply 1166 graph input
features. Basic-GTM profiles require only ESMC, DSSP and distances.

Use the original feature conventions for numerical reproduction. Arbitrary
arrays with the correct shape are not equivalent. MSA depth, row selection,
pooling, sequence/structure alignment and embedding model versions affect
predictions. The original package uses `MSA_Feature`, not a later feature
revision. Missing, misaligned or nonfinite inputs produce an error.

For the supplied main benchmark, TM scores, qualifying mappings and reference
labels are included in `data/main`. For new queries, these inputs must be
prepared against annotated references without using query ground-truth labels.
