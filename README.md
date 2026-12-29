# MorphoGAT

**Morphology-Aware Graph Attention for Spatial Protein Inference**

MorphoGAT estimates spatial protein abundance from RNA counts, spot coordinates and registered tissue images. Two graph attention branches learn from paired reference sections. One branch uses RNA and the other also receives image descriptors. At inference, the model weights the branches by protein-specific spatial coherence and updates the predictions over a local morphology graph.

This repository contains data preparation, training, seven ablation controls, held-out evaluation and prediction for an unlabeled section. External comparison methods are maintained separately.

## Installation

Use a clean Python 3.10–3.12 environment. The examples use a POSIX shell from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m morphogat --help
python -m unittest discover -s tests -v
```

The tests use small synthetic sections on CPU and require no downloads. Full training uses dense gene matrices and whole-section graphs. A CUDA-enabled PyTorch build and a GPU with sufficient memory are recommended. Specify `--device cpu` or `--device cuda:0` to override automatic selection.

## Prepare the reference data

```bash
python -m morphogat prepare --data data
```

The command downloads eight files from 10x Genomics, verifies their SHA-256 digests against [sources.csv](morphogat/sources.csv), and converts the filtered matrices and spatial archives to one NPZ file per section. To work offline, place all eight files in the data directory using the filenames in the manifest before running the same command. A failed checksum stops processing. Inspect or replace the affected file before retrying. Conversion regenerates the four NPZ files and `qc.csv`.

| Held-out group | Section | Image | Expected retained spots |
| --- | --- | --- | ---: |
| Breast | Breast_Cancer | IF | 4,156 |
| Brain | Glioblastoma | IF | 5,636 |
| Tonsil | Tonsil | H&E | 4,191 |
| Tonsil | Tonsil_AddOns | H&E | 4,906 |

Each fold trains on the other tissue groups. The two tonsil sections are always held out together. Quality control requires a positive library size, at least 700 detected genes, a mitochondrial fraction at most 0.35 and a spot center inside the registered image. The converter merges the two PTPRC channels and excludes controls, nonshared channels, PCNA and VIM. The shared panel contains 28 targets.

## Train and evaluate

Run one fold first. Use a new output directory for each command.

```bash
python -m morphogat train --data data --groups Breast --seeds 17 --output runs/breast
```

Run the full model on all three folds with the benchmark seeds, or run the five-seed ablation study.

```bash
python -m morphogat train --data data --seeds 17 29 43 --output runs/benchmark
python -m morphogat train --data data --ablations --output runs/ablation
```

The defaults are 60 epochs per branch and seeds 17, 29, 43, 71 and 89. The optional `--epochs` flag changes the training budget. Each branch receives one optimizer update per training section per epoch. Gene selection, normalization and PCA are fitted on the training sections. Graph construction and image recentering use the entire unlabeled target section. Held-out protein values are used for scoring.

| Output key | Configuration |
| --- | --- |
| full | Both branches, learned image gate, coherence weighting and neighborhood update |
| image_expert_only | Joint branch with the neighborhood update |
| fixed_early_gate | Image multiplier fixed at one |
| fixed_late_gate | Equal branch weights for every protein |
| no_adaptive_gating | Both weighting mechanisms fixed |
| no_histology | Two RNA branches without the image-guided update |
| no_image_fusion | Two RNA branches with the image-guided update |
| permuted | Within-section image permutation before fusion and graph construction |

The second RNA branch uses a seed offset of 1,000. Permutations are generated separately for each training and test section. Controls that only change inference reuse their fitted branches.

## Output files

- `run.json` records the selected groups, seeds, model settings and training budget.
- `proteins.csv` gives per-protein Spearman correlation, RMSE, MAE, spot count and second-branch weight.
- `sections.csv` aggregates the 28 targets within each section. Section correlation is the median across proteins.
- `runs.csv` averages the two tonsil sections before giving each selected group equal weight. A one-group run describes only that group.
- `summary.csv` averages runs, reports sample SD and counts strict paired wins for the full model. SD is undefined for one seed.
- Each group directory stores a fitted preprocessor. Each seed directory holds the two full-model checkpoints and paired test predictions.

Errors use transformed protein abundance. If a protein has constant measured or predicted values, inspect the undefined correlations in the per-protein output. The evaluator stops before reporting a macro score for an incomplete panel.

## Predict an unlabeled section

The following command uses the checkpoint from the first training example. It ignores protein arrays even when they are present in the input.

```bash
python -m morphogat predict --run runs/breast --group Breast --seed 17 --section data/Breast_Cancer.npz --output prediction.npz
```

For another section, supply a quality-controlled NPZ file with aligned row order and the fields below. Use Unicode arrays for identifiers. The section must contain the training genes and at least two spots with positive RNA libraries.

| Field | Shape | Contents |
| --- | --- | --- |
| counts | N × G | Raw RNA counts |
| genes | G | Unique gene names |
| spot_ids | N | Unique spot identifiers |
| spatial | N × 2 | Registered x and y coordinates |
| image_features | N × 65 | Raw descriptors from `describe_patch` in [datasets.py](morphogat/datasets.py) |
| image_valid | N | Boolean validity flag |
| protein, proteins | N × P, P | Raw ADT counts and names for paired training or evaluation only |

Image descriptors use 64 × 64 RGB patches centered on the high-resolution tissue image with white padding at the boundary. The output contains `barcodes`, `proteins` and `pred`. Predictions are on the transformed scale log(1 + ADT / training scale). The command requires an unused output filename.

## Reproducibility and citation

The implementation removes unused parameters and historical model paths. Changing the order of parameter initialization can change fitted weights for a given seed. GPU operations can also vary between runs. Train new checkpoints with this package. The four reference sections informed method development and the repeated seeds describe training variability.

See [CITATION.cff](CITATION.cff) for authorship. The source datasets are distributed by 10x Genomics under their own terms. This repository contains no patient data, raw images or pretrained weights.

## License status

This is a pre-release research package. No open-source license has been granted.
