# RGRSF: Region-Guided Relational Semantic Fusion for Transformer-Based Image Captioning

[Tiếng Việt](README_VI.md)

RGRSF generates English captions by combining frozen CLIP visual patches with region-grounded relational semantics from RelTR scene graphs. A directed GNN contextualizes entities and relations, fusion combines visual and graph tokens, and a Transformer decoder generates the caption.

The experiment pipeline follows this order.

1. Prepare COCO images, annotations and pretrained resources.
2. Extract visual patch features.
3. Encode object/predicate labels and build the caption vocabulary.
4. Extract RelTR subject–predicate–object predictions and bounding boxes.
5. Build scene graphs and region-to-patch grounding.
6. Train CE end-to-end, or pretrain predicate prediction and train with a frozen GNN.
7. Fine-tune the corresponding CE checkpoint with SCST.
8. Evaluate, aggregate three seeds and run inference on new images.

## Model configurations

| Model | CLI/checkpoint ID | GNN | Fusion | Spatial guidance |
|---|---|---|---|---|
| Baseline | B0 | No | None | N/A |
| Graph-only | B1 | Yes | None | N/A |
| GConcat | B2 | Yes | Concatenation | N/A |
| GOneF | B3 | Yes | One-directional | No |
| BiDirF | A00 | No | Bidirectional | No |
| SBiF | A01 | No | Bidirectional | Yes |
| GBiF | A10 | Yes | Bidirectional | No |
| GSBiF | A11 | Yes | Bidirectional | Yes |

These are the reporting names used in this README and its result tables. Python and PowerShell commands continue to accept the existing IDs. For example, `--variant A11` selects GSBiF, the full RGRSF configuration. The historical ID B4 has the same architecture as GBiF/A10 and is omitted from the eight-model comparison.

GOneF uses visual queries to read semantic tokens in one direction. Graph-only still uses region visual features inside its graph tokens. Spatial guidance denotes the region-to-patch attention bias. Region geometry and pooled visual features remain part of graph representations when that bias is disabled.

## Repository contents

| Location | Purpose |
|---|---|
| `grsf/` | Model, data loading, caption sampling, early stopping, online inference and visualization |
| `grsf_extract/` | Graph construction, bounding-box transforms and grounding masks |
| `grsf_eval/` | Decoding, evaluation loaders, official metric wrappers and SPICE setup |
| Root Python scripts | Preprocessing, CE, GNN pretraining, Frozen CE, SCST, evaluation, aggregation and inference |
| `launchers/` | Three Windows PowerShell suite launchers |
| `tests/` | Unit tests and synthetic integration tests |
| `RelTR/` | Third-party source required by the scene-graph extractor |

Datasets, checkpoints, feature caches, experiment outputs, local archives and `docs/` are excluded from the source package and Git scope. Runtime names such as `grsf/`, `graph_v2` and `caption_vocab_v2.json` remain compatible with existing checkpoints and manifests.

## 1. Environment

Run the commands from the repository root. If the repository is already available locally, start at virtual-environment creation. The repository URL currently uses its earlier RGVRF spelling.

```powershell
git clone https://github.com/reawyn06/rgvrf-image-captioning.git RGRSF
Set-Location .\RGRSF
py -3.14 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
java -version
```

The pinned requirements record Python 3.14, PyTorch 2.11.0 with CUDA 12.8 and the project's dependency versions. Verify GPU support before full extraction/training. A clean installation on a different machine remains to be tested. Use the project's environment with the supplied RelTR integration.

Java is required for PTB tokenization and METEOR. SPICE additionally needs the Stanford resources installed by the scorer setup command. A compatible Java 8 environment was used in the recorded full evaluations.

```powershell
# Optionally set this to your installed Java executable.
# $env:GRSF_JAVA = 'C:\path\to\java.exe'
& $py check_eval.py --metrics core
# Install SPICE resources and check the full metric profile.
& $py check_eval.py --download-spice --metrics full
```

## 2. Dataset and pretrained assets

Use MS-COCO 2014 with the Karpathy split. The logical training split combines train and restval, with 113,287 images. Validation and test each contain 5,000 images. Physical image folders remain train2014 and val2014.

```text
datasets/coco/
  dataset_coco.json
  annotations/
    captions_train2014.json
    captions_val2014.json
  images/
    train2014/COCO_train2014_000000000009.jpg
    val2014/COCO_val2014_000000000042.jpg
RelTR/ckpt/checkpoint0149.pth
```

The Karpathy JSON drives caption training and logical splits. Official COCO caption annotations provide the physical image lists used by visual extraction. Acquire these resources from their publishers, and retain their hashes with your experiment.

### RelTR source and weights

The official RelTR source is available from the following repository. If this source package already contains `RelTR/`, the guard below uses that directory. Download the Visual Genome pretrained checkpoint linked by the upstream repository and place it at `RelTR/ckpt/checkpoint0149.pth` before checking its hash. [RelTR repository and pretrained model instructions](https://github.com/yrcong/RelTR#2-usage)

```powershell
if (-not (Test-Path .\RelTR)) {
    git clone https://github.com/yrcong/RelTR.git RelTR
    if ($LASTEXITCODE -ne 0) { throw 'RelTR clone failed' }
}
if (-not (Test-Path .\RelTR\models\reltr.py)) { throw 'Incomplete RelTR source directory' }
Get-FileHash .\RelTR\models\reltr.py -Algorithm SHA256
Get-FileHash .\RelTR\ckpt\checkpoint0149.pth -Algorithm SHA256
```

For a separately cloned RelTR checkout, record its commit with `git -C RelTR rev-parse HEAD`. Existing experiment checkpoints bind to the RelTR model-source hash and pretrained-weight hash. Restoring an old experiment requires the matching source and weights. A newly cloned upstream revision may produce a different provenance fingerprint.

## 3. Visual preprocessing

CLIP ViT-B/16 uses RGB images, shortest-edge resize to 224, center crop to 224 and a 14×14 patch grid. The extractor takes the vision model's last hidden state and removes the CLS token. Each image produces a tensor of shape `(196, 768)`.

Replace the revision string below with the resolved Hugging Face commit for `openai/clip-vit-base-patch16`. Keep the same commit for visual and text-label extraction.

```powershell
$clipRevision = 'REPLACE_WITH_THE_RESOLVED_CLIP_COMMIT'
& $py extract_visual_features_coco2014.py --root . --backbone clip --revision $clipRevision --device cuda --batch-size 32 --splits val2014 train2014
if ($LASTEXITCODE -ne 0) { throw 'Visual extraction incomplete' }
```

The default output is `features/visual_clip/<physical_split>/<image_id>.pt`. The optional ViT branch uses `--backbone vit` and writes to `features/visual/`. RGRSF uses the CLIP branch. `--splits val2014` processes only the physical validation-image folder, which contains images from multiple logical Karpathy splits.

The extractor records `manifest.json` with the resolved revision, processor/model configuration, library versions, device and batch size. Per-split source records contain annotation hashes. Cached tensors are skipped after successful load, shape/type checks and NaN/Inf checks. Image, cache and extraction errors appear in `report_<split>.json`. Incomplete runs return a nonzero exit status.

For a historical cache without a provenance manifest, choose a separate `--output-root` for a verified rebuild. Training reads from `features/visual_clip/`, so use a separate project root for a complete independent reproduction.

## 4. Label embeddings and caption vocabulary

Encode object and predicate labels using the same frozen CLIP revision. Build the caption vocabulary using Karpathy train/restval captions with a minimum frequency of five.

```powershell
& $py build_label_vocab.py --root . --model openai/clip-vit-base-patch16 --revision $clipRevision --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Label vocabulary failed' }
& $py prepare_caption_vocab.py --root . --min-count 5
if ($LASTEXITCODE -ne 0) { throw 'Caption vocabulary failed' }
```

Outputs are `features/reltr_label_clip_vocab_v2.pt` and `data/caption_vocab_v2.json`. These files are shared across variants and seeds.

## 5. Scene-graph preprocessing

### 5.1. Extract relations and boxes

RelTR predicts subject–predicate–object triples and subject/object bounding boxes. The extraction policy below uses threshold 0.25 and top-k 30. Selection is based on the product of subject, object and predicate probabilities.

```powershell
& $py extract_reltr.py --root . --checkpoint RelTR/ckpt/checkpoint0149.pth --threshold 0.25 --top-k 30 --splits train val test --device cuda
if ($LASTEXITCODE -ne 0) { throw 'RelTR extraction failed' }
```

Raw records and manifests are written to `data/reltr_v2/full/train/`, `val/` and `test/`. The extractor checks fingerprints when reusing existing output. A limited pilot uses `--limit N` and a separate pilot directory. Full graph construction uses full extraction.

### 5.2. Build grounded graphs

Entity occurrences with matching labels are merged using IoU 0.5. Edges preserve ordered subject/object roles. Grounding transforms original boxes into the same CLIP crop frame and computes patch overlaps. Empty graphs and boxes outside the crop retain their defined null/zero-mask behavior.

```powershell
foreach ($split in 'train','val','test') {
    & $py build_graph.py --root . --raw-dir "data/reltr_v2/full/$split" --merge-iou 0.5 --clip-preprocess hf_shortest224_center224
    if ($LASTEXITCODE -ne 0) { throw "Graph build failed for $split" }
}
```

Each command prints a path such as `features/graph_v2/<fingerprint>/train`. Record the actual train, validation and test paths and inspect the generated `manifest.json` and `summary.json`. Train should contain 113,287 images, and validation/test should each contain 5,000. Fingerprints depend on extraction settings, split content and source hashes, so freshly generated paths can differ from historical launcher defaults.

## 6. Training workflows

### 6.1. Shared settings

Replace all three graph paths below with builder output. Choose a variant ID from the configuration table and one seed. Repeat each requested variant with seeds 49, 206 and 1404. Each command must finish successfully before its dependent stage runs.

```powershell
$train = 'features/graph_v2/TRAIN_FINGERPRINT/train'
$val = 'features/graph_v2/VAL_FINGERPRINT/val'
$test = 'features/graph_v2/TEST_FINGERPRINT/test'
$variant = 'A11' # GSBiF
$seed = 49
$tag = "${variant}_seed$seed"
$common = @('--root','.',
    '--train-graph',$train,'--val-graph',$val,
    '--variant',$variant,'--seed',"$seed",
    '--caption-policy','one-per-image',
    '--batch-size','8','--accumulation','2','--workers','2',
    '--lr','0.0001','--scheduler','none','--schedule-epochs','40','--device','cuda')
```

The suite settings use one caption per image per epoch, batch size 8, accumulation 2, two workers, AdamW with LR 1e-4, a fixed LR schedule, a maximum of 40 CE epochs and patience 10. The default model has hidden dimension 768, eight attention heads, two GNN layers, three decoder layers and dropout 0.1. The explicit commands preserve the suite's settings, which differ from some entrypoint defaults.

### 6.2. End-to-end CE

```powershell
& $py train_grsf.py @common --run-dir "runs/ce/$tag" --epochs 40 --patience 10 --min-delta 0
if ($LASTEXITCODE -ne 0) { throw 'CE training failed' }
```

Select `best_val_cider.pt` using validation CIDEr. `best_val_ce.pt` tracks the CE-loss criterion and `last.pt` supports epoch-boundary resume.

### 6.3. Predicate pretraining

For a GNN-based configuration, pretrain predicate prediction on the RelTR pseudo-labels. Predicate inputs are masked on all edges, including parallel and reverse edges. The best checkpoint minimizes validation predicate CE.

```powershell
& $py train_grsf_frozen.py @common --run-dir "runs/predicate/$tag" --pretrain-epochs 5
if ($LASTEXITCODE -ne 0) { throw 'Predicate pretraining failed' }
```

The five-variant Frozen suite pretrains A11/GSBiF once per seed and reuses its compatible node, geometry, edge and GNN blocks for A10, A11, B1, B2 and B3. The example above uses A11. To follow that suite for another variant, use the A11 predicate checkpoint from the same seed.

### 6.4. Frozen GNN CE

```powershell
$gnn = "runs/predicate/$tag/best_predicate.pt"
& $py train_grsf_frozen.py @common --frozen-gnn $gnn --run-dir "runs/frozen/$tag" --epochs 40 --patience 10 --min-delta 0
if ($LASTEXITCODE -ne 0) { throw 'Frozen CE failed' }
```

The four pretrained blocks are frozen and remain in evaluation mode during caption training. The caption stage receives the real predicate embeddings again. Baseline, BiDirF and SBiF have no GNN and use their corresponding CE controls. Their rows in the workbook's Frozen comparison are shared controls.

### 6.5. SCST fine-tuning

Use the CE checkpoint from the matching variant, seed and training family. SCST inherits its model and vocabulary and uses CIDEr-D reward with a CE anchor of 1.0. The following commands retain LR 1e-5, five epochs and patience 2.

```powershell
$scstArgs = @('--root','.',
    '--train-graph',$train,'--val-graph',$val,
    '--epochs','5','--patience','2','--lr','0.00001','--ce-anchor','1.0',
    '--batch-size','8','--accumulation','2','--workers','2','--device','cuda')
& $py train_grsf_scst.py @scstArgs --ce-checkpoint "runs/ce/$tag/best_val_cider.pt" --run-dir "runs/scst/$tag"
if ($LASTEXITCODE -ne 0) { throw 'End-to-end SCST failed' }
& $py train_grsf_scst_frozen.py @scstArgs --ce-checkpoint "runs/frozen/$tag/best_val_cider.pt" --run-dir "runs/scst_frozen/$tag"
if ($LASTEXITCODE -ne 0) { throw 'Frozen SCST failed' }
```

### 6.6. Suite launchers

The launchers select variants/seeds and handle existing runs. They target the recorded suite directories and graph fingerprints. For rebuilt features, use the explicit Python commands above or configure the launcher graph paths to the matching manifests.

```powershell
.\launchers\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Train -Variants A11 -Seeds 49,206,1404 -Resume -Python $py
.\launchers\Run_GRSF_Frozen_5Epoch_3Seeds.ps1 -Stage Train -Variants A11 -Seeds 49,206,1404 -Resume -Python $py
.\launchers\Run_GRSF_SCST_EndToEnd_3Seeds.ps1 -Variants A11 -Seeds 49,206,1404 -Python $py
.\launchers\Run_GRSF_SCST_EndToEnd_3Seeds.ps1 -Frozen -Variants A11 -Seeds 49,206,1404 -Python $py
```

CE/Frozen launchers accept `-Stage Train`, `Evaluate` or `Both`, a split and a metric profile. CE accepts cider/core/full, while the Frozen suite accepts core/full. The SCST launcher supports `-Frozen`, `-CeRoot`, `-CheckpointName` and `-OutputRoot`. It skips completed SCST runs before requiring the CE checkpoint.

## 7. Resume and checkpoint provenance

Append `--resume` to the same CE, Frozen CE or SCST command with a compatible `last.pt`. Keep the original run path and configuration. Resume validates settings and source provenance before restoring optimizer, early stopping, epoch and RNG state. Scheduler state is restored when applicable. The source-rename map permits only its recorded before/after hash pairs.

Predicate pretraining has no resume support. Historical runs whose `last.pt` was removed remain usable through their compatible best checkpoints for evaluation/inference. Choose a new run directory when starting a new experiment. Existing evaluation directories require a matching protocol or a new output path. Suite evaluation supports `-EvalTag` for a separate result directory.

## 8. Evaluation and aggregation

Choose model settings on validation, then evaluate test. Full evaluation uses the Karpathy test split, beam size 2, length penalty 0.8 and at most 31 generated tokens including EOS.

```powershell
$stage = 'scst_frozen' # ce, frozen, scst, scst_frozen
$ck = "runs/$stage/$tag/best_val_cider.pt"
& $py evaluate_grsf.py --root . --checkpoint $ck --graph-dir $test --split test --metrics full --num-beams 2 --length-penalty 0.8 --max-tokens 31 --batch-size 8 --device cuda --out-dir "results/$stage/${tag}_test"
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
```

The profile `cider` computes CIDEr. `core` adds BLEU-1 to BLEU-4, METEOR and ROUGE-L. `full` adds SPICE. Evaluation stores `protocol.json`, `metrics.json`, `predictions.json`, `references.json` and `per_image.json`.

Repeat evaluation for each seed and variant within the same stage, then aggregate compatible protocols.

```powershell
& $py summarize_experiments.py --inputs "results/$stage/*_test/metrics.json" --out-dir "results/summary_$stage"
if ($LASTEXITCODE -ne 0) { throw 'Aggregation failed' }
```

Aggregation writes per-seed values and mean/sample SD (`ddof=1`). Three-seed reports require all three seeds. JSON metrics use their native scale. The presentation tables below multiply all metrics by 100.

## 9. Recorded results

Source: the supplied workbook **Kết quả GRSF.xlsx**, sheet **Kết quả GRSF Mean STD**. Values below are copied from its mean/SD blocks with the new model names. All eight metrics are displayed on a **100-times-native scale**, as in the workbook. For example, CIDEr 133.32 corresponds to native CIDEr 1.3332.

The experiment seeds are 49, 206 and 1404. The mean and sample SD use three seeds. The per-seed sheet contains the detailed records. Summary values were checked against those rounded records where available, allowing for displayed rounding. The Frozen tables reuse Baseline, BiDirF and SBiF controls, which have no GNN. No new evaluation was run to populate these tables.

The existing protocol files identify Karpathy test with 5,000 images, beam 2, length penalty 0.8 and 31 generated tokens. Matching protocol and checkpoint hashes are required to reproduce an individual row.

### End-to-end CE

Source range / Vùng nguồn: `Kết quả GRSF Mean STD!A25:I32`.

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (B0) | 75.95 ± 0.24 | 59.81 ± 0.23 | 45.74 ± 0.13 | 34.68 ± 0.20 | 28.31 ± 0.20 | 56.78 ± 0.21 | 116.91 ± 0.70 | 21.71 ± 0.10 |
| Graph-only (B1) | 73.15 ± 0.36 | 56.63 ± 0.44 | 42.76 ± 0.42 | 32.18 ± 0.48 | 26.94 ± 0.18 | 54.84 ± 0.33 | 106.37 ± 0.30 | 19.99 ± 0.20 |
| GConcat (B2) | 75.64 ± 0.38 | 59.44 ± 0.34 | 45.50 ± 0.38 | 34.54 ± 0.43 | 28.42 ± 0.01 | 56.67 ± 0.15 | 116.09 ± 0.66 | 21.57 ± 0.07 |
| GOneF (B3) | 75.84 ± 0.27 | 59.74 ± 0.41 | 45.89 ± 0.28 | 35.05 ± 0.22 | 28.51 ± 0.12 | 56.93 ± 0.04 | 117.94 ± 0.23 | 21.72 ± 0.07 |
| BiDirF (A00) | 76.35 ± 0.23 | 60.40 ± 0.40 | 46.50 ± 0.43 | 35.44 ± 0.43 | 28.67 ± 0.15 | 57.16 ± 0.32 | 118.84 ± 0.58 | 22.04 ± 0.24 |
| SBiF (A01) | 76.57 ± 0.31 | 60.54 ± 0.39 | 46.60 ± 0.53 | 35.45 ± 0.53 | 28.64 ± 0.19 | 57.23 ± 0.27 | 118.88 ± 0.79 | 21.95 ± 0.09 |
| GBiF (A10) | 75.97 ± 0.35 | 60.01 ± 0.49 | 46.18 ± 0.52 | 35.30 ± 0.53 | 28.58 ± 0.14 | 57.06 ± 0.18 | 118.20 ± 0.77 | 21.84 ± 0.23 |
| GSBiF (A11) | 75.95 ± 0.30 | 59.82 ± 0.20 | 45.92 ± 0.03 | 35.04 ± 0.19 | 28.56 ± 0.10 | 56.96 ± 0.12 | 117.86 ± 0.65 | 21.66 ± 0.14 |

### End-to-end SCST

Source range / Vùng nguồn: `Kết quả GRSF Mean STD!A36:I43`.

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (B0) | 78.80 ± 0.19 | 64.62 ± 0.13 | 50.61 ± 0.20 | 38.16 ± 0.21 | 29.41 ± 0.08 | 58.08 ± 0.03 | 127.71 ± 0.69 | 21.63 ± 0.14 |
| Graph-only (B1) | 77.45 ± 0.26 | 61.87 ± 0.33 | 47.89 ± 0.31 | 36.82 ± 0.32 | 27.72 ± 0.06 | 57.09 ± 0.18 | 119.03 ± 0.63 | 20.74 ± 0.07 |
| GConcat (B2) | 80.08 ± 0.11 | 64.85 ± 0.06 | 50.88 ± 0.14 | 39.46 ± 0.14 | 29.37 ± 0.09 | 59.17 ± 0.05 | 130.06 ± 0.31 | 22.65 ± 0.08 |
| GOneF (B3) | 80.29 ± 0.20 | 65.15 ± 0.36 | 51.16 ± 0.44 | 39.67 ± 0.45 | 29.70 ± 0.22 | 59.47 ± 0.23 | 130.99 ± 0.23 | 23.01 ± 0.11 |
| BiDirF (A00) | 80.12 ± 0.08 | 65.11 ± 0.08 | 51.18 ± 0.16 | 39.77 ± 0.26 | 29.66 ± 0.02 | 59.38 ± 0.14 | 132.19 ± 0.37 | 22.92 ± 0.03 |
| SBiF (A01) | 80.39 ± 0.53 | 65.35 ± 0.51 | 51.40 ± 0.52 | 40.01 ± 0.56 | 29.73 ± 0.11 | 59.57 ± 0.15 | 132.28 ± 0.69 | 22.87 ± 0.13 |
| GBiF (A10) | 80.43 ± 0.05 | 65.34 ± 0.12 | 51.38 ± 0.13 | 39.91 ± 0.13 | 29.69 ± 0.12 | 59.51 ± 0.11 | 131.83 ± 0.32 | 22.90 ± 0.08 |
| GSBiF (A11) | 79.98 ± 0.42 | 64.82 ± 0.40 | 50.86 ± 0.35 | 39.44 ± 0.38 | 29.52 ± 0.01 | 59.28 ± 0.07 | 130.97 ± 0.46 | 22.83 ± 0.08 |

### Frozen GNN CE

Source range / Vùng nguồn: `Kết quả GRSF Mean STD!A3:I10`.

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (B0) | 75.95 ± 0.24 | 59.81 ± 0.23 | 45.74 ± 0.13 | 34.68 ± 0.20 | 28.31 ± 0.20 | 56.78 ± 0.21 | 116.91 ± 0.70 | 21.71 ± 0.10 |
| Graph-only (B1) | 73.36 ± 0.36 | 57.00 ± 0.36 | 43.16 ± 0.31 | 32.52 ± 0.23 | 26.77 ± 0.02 | 54.90 ± 0.15 | 105.85 ± 0.62 | 19.89 ± 0.04 |
| GConcat (B2) | 76.20 ± 0.72 | 60.14 ± 0.59 | 46.15 ± 0.45 | 35.15 ± 0.27 | 28.35 ± 0.01 | 56.86 ± 0.30 | 117.60 ± 0.48 | 21.70 ± 0.06 |
| GOneF (B3) | 76.35 ± 0.20 | 60.31 ± 0.09 | 46.40 ± 0.15 | 35.40 ± 0.32 | 28.70 ± 0.11 | 57.29 ± 0.16 | 118.76 ± 0.84 | 21.84 ± 0.21 |
| BiDirF (A00) | 76.35 ± 0.23 | 60.40 ± 0.40 | 46.50 ± 0.43 | 35.44 ± 0.43 | 28.67 ± 0.15 | 57.16 ± 0.32 | 118.84 ± 0.58 | 22.04 ± 0.24 |
| SBiF (A01) | 76.57 ± 0.31 | 60.54 ± 0.39 | 46.60 ± 0.53 | 35.45 ± 0.53 | 28.64 ± 0.19 | 57.23 ± 0.27 | 118.88 ± 0.79 | 21.95 ± 0.09 |
| GBiF (A10) | 76.34 ± 0.67 | 60.35 ± 0.42 | 46.42 ± 0.18 | 35.42 ± 0.04 | 28.55 ± 0.04 | 57.20 ± 0.14 | 118.44 ± 0.64 | 21.96 ± 0.05 |
| GSBiF (A11) | 76.86 ± 0.45 | 60.68 ± 0.47 | 46.59 ± 0.39 | 35.48 ± 0.26 | 28.57 ± 0.13 | 57.19 ± 0.22 | 119.01 ± 0.83 | 21.90 ± 0.11 |

### Frozen GNN SCST

Source range / Vùng nguồn: `Kết quả GRSF Mean STD!A14:I21`.

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (B0) | 78.80 ± 0.19 | 64.62 ± 0.13 | 50.61 ± 0.20 | 38.16 ± 0.21 | 29.41 ± 0.08 | 58.08 ± 0.03 | 127.71 ± 0.69 | 21.63 ± 0.14 |
| Graph-only (B1) | 77.66 ± 0.50 | 62.25 ± 0.48 | 48.29 ± 0.41 | 37.17 ± 0.38 | 27.54 ± 0.25 | 57.15 ± 0.22 | 118.84 ± 0.76 | 20.64 ± 0.22 |
| GConcat (B2) | 80.65 ± 0.68 | 65.55 ± 0.54 | 51.53 ± 0.14 | 40.07 ± 0.12 | 29.30 ± 0.08 | 59.36 ± 0.28 | 131.58 ± 0.39 | 22.79 ± 0.09 |
| GOneF (B3) | 80.79 ± 0.24 | 65.72 ± 0.65 | 51.42 ± 0.40 | 39.64 ± 0.32 | 29.69 ± 0.12 | 59.62 ± 0.12 | 132.81 ± 0.19 | 22.99 ± 0.23 |
| BiDirF (A00) | 80.12 ± 0.08 | 65.11 ± 0.08 | 51.18 ± 0.16 | 39.77 ± 0.26 | 29.66 ± 0.02 | 59.38 ± 0.14 | 132.19 ± 0.37 | 22.92 ± 0.03 |
| SBiF (A01) | 80.39 ± 0.53 | 65.35 ± 0.51 | 51.40 ± 0.52 | 40.01 ± 0.56 | 29.73 ± 0.11 | 59.57 ± 0.15 | 132.28 ± 0.69 | 22.87 ± 0.13 |
| GBiF (A10) | 80.79 ± 1.04 | 65.67 ± 0.84 | 51.61 ± 0.57 | 40.03 ± 0.40 | 29.66 ± 0.06 | 59.64 ± 0.23 | 132.07 ± 1.31 | 23.02 ± 0.30 |
| GSBiF (A11) | 80.89 ± 0.28 | 65.68 ± 0.30 | 51.78 ± 0.60 | 40.25 ± 0.61 | 29.73 ± 0.37 | 59.73 ± 0.45 | 133.32 ± 1.22 | 23.20 ± 0.16 |

Workbook SHA-256: `c4ab3e8be4958f6117ce208a55b7b4e74628278a02674bf30bd443d7a4d300d6`.


## 10. Image inference, export and tests

Use a checkpoint with matching RelTR/CLIP provenance. Image inference extracts visual patches, relations and grounding online.

```powershell
& $py infer_image.py --root . --checkpoint $ck --image 'C:\images\example.jpg' --out-dir demo-output/example --device cuda
& $py export_model.py --checkpoint $ck --out-dir deployment/model
& $py -B -m unittest discover -s tests -v
```

The local source was checked with unit/synthetic integration tests, selected real checkpoints and small evaluation subsets. Reproducing every historical score on a clean installation remains unverified. Historical visual caches lack revision manifests, and historical last checkpoints were removed. One saved Frozen GSBiF/A11 seed 49 evaluation references a different checkpoint hash from the currently stored best checkpoint. Preserve the original protocol and matching checkpoint when comparing results.

## License

Project-authored code is licensed under the [MIT License](LICENSE). RelTR and code derived from DETR retain their upstream copyright notices and licensing terms. Datasets and pretrained weights follow their publishers' terms.
