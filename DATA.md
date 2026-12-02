# Benchmark data

`data/manifest.json` records the exact packaged counts and SHA256 identifiers.
Residue labels are binary vectors aligned to the corresponding full sequences.
JSON objects use protein accession IDs as keys. FASTA headers contain IDs only.

## Main 30% identity benchmark

| File | Contents |
| --- | --- |
| `data/main/query_ids.txt` | Exact 592 evaluation queries in their original order |
| `data/main/query_sequences.fasta` | Matching query sequences |
| `data/main/query_labels.json` | Ground truth for evaluation only |
| `data/main/reference_ids.txt` | Exact reference columns of the archived TM matrix |
| `data/main/reference_sequences.fasta` | Sequences for that reference pool |
| `data/main/reference_labels.json` | Reference annotations used by structural transfer |
| `data/main/development_pool_ids.txt` | Recovered historical train/validation candidate pool |
| `data/main/structure/tm_results.npz` | Original TM matrix and reference/query ID axes |
| `data/main/structure/mappings/` | Residue mappings needed by the fixed cutoff 0.8 |

The label vectors preserve the historical benchmark's positive-site definition,
including active, binding, metal-binding and other supplied site annotations.
Use the supplied vectors to reproduce the reported metrics.

`reference_ids.txt` defines the reference columns of the supplied matrix.
`development_pool_ids.txt` contains the combined development pool.

The matrix is keyed by `test_ids` and `train_ids`. Mapping files are named
`QUERY_REFERENCE.npz` and store 1-based query/reference residue indices
`i_idx`/`j_idx`, with a `tm_score` weight. The matrix uses reference-length
normalized TM scores. Only mappings meeting the released0.8 cutoff are
packaged; lowering this cutoff requires additional mappings. Query ground
truth and reference annotations are provided in separate JSON files.

## 40% identity basic-GTM benchmark

`data/homology40/query_ids.txt`, `query_sequences.fasta` and
`query_labels.json` provide the 1341-query cohort for `homology40`. This profile
uses ESMC, DSSP and distance features.

## Source and feature availability

The historical benchmark was assembled from M-CSA and UniProt annotations.
The packaged sequence records are from UniProt. UniProt data are provided
under CC BY 4.0; see <https://www.uniprot.org/help/license> and cite the UniProt
Consortium. The supplied FASTA files and label vectors define the benchmark
version used for these results.

Large ESMC/MSA/DSSP/distance feature arrays and protein structure files are
external inputs. Their required shapes are in [FEATURES.md](FEATURES.md).
The released saved predictions support direct metric checking without them;
fresh network inference additionally requires those feature arrays.
