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

The names below follow Table 2 of the paper.

| Configuration | GNN message passing | Region guidance | Feature-use strategy |
|---|---|---|---|
| A00 | No | No | Bidirectional cross-attention |
| A01 | No | Yes | Bidirectional cross-attention |
| A10 | Yes | No | Bidirectional cross-attention |
| A11 | Yes | Yes | Bidirectional region-guided cross-attention |
| B0 | No | N/A | Visual-only, patch sequence |
| B1 | Yes | N/A | Triplet-only, including label semantics, regional features and geometry |
| B2 | Yes | N/A | Concatenated patch and triplet-token sequences |
| B3 | Yes | No | One-directional, patches retrieve triplet tokens |

**J** denotes joint GNN training. **F** denotes predicate pretraining followed by freezing. The proposed **RGRSF is A11-F**. A00, A01 and B0 are common controls. The five GNN-based configurations each have J and F versions, giving 13 configurations in Table 4.

Use the base ID in `--variant`. For example, `train_grsf.py --variant A11` trains A11-J, while `train_grsf_frozen.py --variant A11 --frozen-gnn ...` trains A11-F. Select the corresponding SCST trainer for that family. B4 is retained as a compatibility alias for A10 and is excluded from the reported sweep.

Disabling region guidance disables the attention bias while retaining regional and geometric features in the triplet tokens. B3 updates the visual branch through one-directional attention and preserves the triplet sequence in decoder memory.

## Report-aligned experiment scope

The implementation follows Sections 3 and 4.2 of RGRSF_TAIMMA_v2_Vi-En.pdf. The proposed RGRSF setting is **A11-F**. J denotes joint training and F denotes predicate pretraining followed by freezing. The 13 reported configurations are the shared controls A00, A01 and B0, plus A10-J/F, A11-J/F, B1-J/F, B2-J/F and B3-J/F. The CLI takes the base variant ID and the trainer selects J or F. B4 is an architectural alias for A10 and is excluded from the default sweep.

| Component | Report setting |
|---|---|
| Image and label encoders | Frozen CLIP ViT-B/16, 196 x 768 patch features, 512-dimensional label embeddings |
| Scene graphs | RelTR ResNet-50, checkpoint0149.pth, confidence 0.3, top-k 30, merge IoU 0.5 |
| Relational encoder | Directed GNN, two layers, dropout 0.1, six 128-dimensional projections per triplet |
| Fusion and decoder | Hidden dimension 768, eight heads, bidirectional soft grounding bias, three decoder layers, FFN 3072, tied word/output weights |
| CE | AdamW, LR 1e-4, weight decay 0.01, 40 epochs maximum, patience 10, min_delta 0, batch 8, accumulation 2, workers 2, no scheduler |
| Frozen GNN | Five predicate-pretraining epochs; minimum validation predicate CE; four blocks remain frozen/eval during CE and SCST |
| SCST | AdamW, LR 1e-5, weight decay 0.01, five epochs maximum, patience 2, CE anchor 1.0, batch 8, accumulation 2 |
| Checkpoint selection | Highest validation CIDEr; SCST includes the CE checkpoint as the epoch-0 candidate |
| Test decoding | Beam 2, length penalty 0.8, 31 generated tokens including EOS |
| Reporting | Seeds 49/206/1404, mean and sample SD (ddof=1) |

Historical local RelTR manifests used confidence 0.25, while the report specifies 0.3. New extraction defaults and commands use 0.3. Existing manifests, weights and results are preserved and retain their original provenance. A 0.3 rebuild needs a separate project/data root when the existing raw cache contains 0.25 records. Reproducing the report's exact scores remains unverified until this discrepancy is reconciled. No old result is relabelled as a 0.3 result.

The report's core graph, triplet, fusion, decoder and SCST computations remain in the model implementation. Optional legacy model-config fields remain loadable for checkpoint compatibility, while the standalone region-validation extractor and superseded experiment-planning/prediction scripts have been removed.

## Repository contents

| Location | Purpose |
|---|---|
| `grsf/` | Model, data loading, caption sampling, early stopping, online inference and visualization |
| `grsf_extract/` | Graph construction, bounding-box transforms and grounding masks |
| `grsf_eval/` | Decoding, evaluation loaders, official metric wrappers and SPICE setup |
| Root Python scripts | Preprocessing, CE, GNN pretraining, Frozen CE, SCST, evaluation, aggregation and inference |
| `launchers/` | Four Windows PowerShell suite launchers |
| `tests/` | Unit tests and synthetic integration tests |
| `RelTR/` | Third-party source required by the scene-graph extractor |

Datasets, checkpoints, feature caches, experiment outputs, local archives and `docs/` are excluded from the source package and Git scope. Runtime names such as `grsf/`, `graph_v2` and `caption_vocab_v2.json` remain compatible with existing checkpoints and manifests.

## 1. Environment

Run the commands from the repository root. If the repository is already available locally, start at virtual-environment creation. The repository URL currently uses its earlier RGVRF spelling.

```powershell
git clone --recurse-submodules https://github.com/reawyn06/rgvrf-image-captioning.git RGRSF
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
if (Test-Path .\.gitmodules) {
    git submodule update --init RelTR
    if ($LASTEXITCODE -ne 0) { throw 'RelTR submodule initialization failed' }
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

The default output is `features/visual_clip/<physical_split>/<image_id>.pt`. The visual pipeline uses frozen CLIP ViT-B/16. `--splits val2014` processes only the physical validation-image folder, which contains images from multiple logical Karpathy splits.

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

RelTR predicts subject–predicate–object triples and subject/object bounding boxes. The extraction policy below uses threshold 0.3 and top-k 30. Selection is based on the product of subject, object and predicate probabilities.

```powershell
& $py extract_reltr.py --root . --checkpoint RelTR/ckpt/checkpoint0149.pth --threshold 0.3 --top-k 30 --splits train val test --device cuda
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
$variant = 'A11' # A11-J or A11-F
$seed = 49
$tag = "${variant}_seed$seed"
$common = @('--root','.',
    '--train-graph',$train,'--val-graph',$val,
    '--variant',$variant,'--seed',"$seed",
    '--caption-policy','one-per-image',
    '--batch-size','8','--accumulation','2','--workers','2',
    '--lr','0.0001','--scheduler','none','--schedule-epochs','40','--device','cuda')
```

The suite settings use one caption per image per epoch, batch size 8, accumulation 2, two workers, AdamW with LR 1e-4, a fixed LR schedule, a maximum of 40 CE epochs and patience 10. The default model has hidden dimension 768, eight attention heads, two GNN layers, three decoder layers and dropout 0.1. The CE entrypoint defaults now match these report settings.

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

The five-variant Frozen suite pretrains A11 once per seed and reuses its compatible node, geometry, edge and GNN blocks for A10, A11, B1, B2 and B3. The example above uses A11. To follow that suite for another variant, use the A11 predicate checkpoint from the same seed.

### 6.4. Frozen GNN CE

```powershell
$gnn = "runs/predicate/$tag/best_predicate.pt"
& $py train_grsf_frozen.py @common --frozen-gnn $gnn --run-dir "runs/frozen/$tag" --epochs 40 --patience 10 --min-delta 0
if ($LASTEXITCODE -ne 0) { throw 'Frozen CE failed' }
```

The four pretrained blocks are frozen and remain in evaluation mode during caption training. The caption stage receives the real predicate embeddings again. A00, A01 and B0 have no GNN and use their corresponding CE controls. Their rows in the workbook's Frozen comparison are shared controls.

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

The launchers select variants/seeds and handle existing runs. Pass -TrainGraph, -ValGraph and -TestGraph to select the caches built for this experiment. When omitted, Python requires an unambiguous complete graph cache for each split. Suite directories remain explicit in the launcher settings.

```powershell
.\launchers\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Train -Variants A11 -Seeds 49,206,1404 -Resume -TrainGraph $train -ValGraph $val -Python $py
.\launchers\Run_GRSF_Frozen_5Epoch_3Seeds.ps1 -Stage Train -Variants A11 -Seeds 49,206,1404 -Resume -TrainGraph $train -ValGraph $val -Python $py
.\launchers\Run_GRSF_SCST_EndToEnd_3Seeds.ps1 -Variants A11 -Seeds 49,206,1404 -TrainGraph $train -ValGraph $val -Python $py
.\launchers\Run_GRSF_SCST_Frozen_3Seeds.ps1 -Variants A11 -Seeds 49,206,1404 -TrainGraph $train -ValGraph $val -Python $py
```

CE/Frozen launchers accept `-Stage Train`, `Evaluate` or `Both`, a split and a metric profile. CE accepts cider/core/full, while the Frozen suite accepts core/full. Run Frozen SCST directly with `Run_GRSF_SCST_Frozen_3Seeds.ps1`. Its defaults are the Frozen CE suite, variants A10/A11/B1/B2/B3 and seeds 49/206/1404. It shares the SCST implementation, automatically resumes last.pt and skips completed runs. The SCST launcher supports `-Frozen`, `-CeRoot`, `-CheckpointName` and `-OutputRoot`. It skips completed SCST runs before requiring the CE checkpoint.

## 7. Resume and checkpoint provenance

Append `--resume` to the same CE, Frozen CE or SCST command with a compatible `last.pt`. Keep the original run path and configuration. Resume validates settings and source provenance before restoring optimizer, early stopping, epoch and RNG state. Scheduler state is restored when applicable. If an optional historical source-rename map is absent, changed-source resumes are rejected. Exact configuration matching remains supported.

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

## 9. Results reported in the paper

The following table reproduces **Table 4, Section 4.5** of `RGRSF_TAIMMA_v2_Vi-En.pdf`. Values are **mean ± sample SD over seeds 49, 206 and 1404**, evaluated on the Karpathy test split. B-4 denotes BLEU-4, C denotes CIDEr and S denotes SPICE. All three metrics use the paper's presentation scale, **100 times the native JSON score**.

The SCST column reports checkpoint selection over the CE epoch-0 candidate and the fine-tuned epochs. A00, A01 and B0 are shown once as shared controls. The numbers are transcribed from the paper and retain the historical provenance caveat documented above.

| Configuration | CE B-4 | CE C | CE S | SCST B-4 | SCST C | SCST S |
|---|---:|---:|---:|---:|---:|---:|
| A00 | 35.44 ± 0.43 | 118.84 ± 0.58 | 22.04 ± 0.24 | 39.77 ± 0.26 | 132.19 ± 0.37 | 22.92 ± 0.03 |
| A01 | 35.45 ± 0.53 | 118.88 ± 0.79 | 21.95 ± 0.09 | 40.01 ± 0.56 | 132.28 ± 0.69 | 22.87 ± 0.13 |
| A10-J | 35.30 ± 0.53 | 118.20 ± 0.77 | 21.84 ± 0.23 | 39.91 ± 0.13 | 131.83 ± 0.32 | 22.90 ± 0.08 |
| A10-F | 35.42 ± 0.04 | 118.44 ± 0.64 | 21.96 ± 0.05 | 40.03 ± 0.40 | 132.07 ± 1.31 | 23.02 ± 0.30 |
| A11-J | 35.04 ± 0.19 | 117.86 ± 0.65 | 21.66 ± 0.14 | 39.44 ± 0.38 | 130.97 ± 0.46 | 22.83 ± 0.08 |
| **A11-F (RGRSF)** | 35.48 ± 0.26 | 119.01 ± 0.83 | 21.90 ± 0.11 | 40.25 ± 0.61 | 133.32 ± 1.22 | 23.20 ± 0.16 |
| B0 | 34.68 ± 0.20 | 116.91 ± 0.70 | 21.71 ± 0.10 | 38.16 ± 0.21 | 127.71 ± 0.69 | 21.63 ± 0.14 |
| B1-J | 32.18 ± 0.48 | 106.37 ± 0.30 | 19.99 ± 0.20 | 36.82 ± 0.32 | 119.03 ± 0.63 | 20.74 ± 0.07 |
| B1-F | 32.52 ± 0.23 | 105.85 ± 0.62 | 19.89 ± 0.04 | 37.17 ± 0.38 | 118.84 ± 0.76 | 20.64 ± 0.22 |
| B2-J | 34.54 ± 0.43 | 116.09 ± 0.66 | 21.57 ± 0.07 | 39.46 ± 0.14 | 130.06 ± 0.31 | 22.65 ± 0.08 |
| B2-F | 35.15 ± 0.27 | 117.60 ± 0.48 | 21.70 ± 0.06 | 40.07 ± 0.12 | 131.58 ± 0.39 | 22.79 ± 0.09 |
| B3-J | 35.05 ± 0.22 | 117.94 ± 0.23 | 21.72 ± 0.07 | 39.67 ± 0.45 | 130.99 ± 0.23 | 23.01 ± 0.11 |
| B3-F | 35.40 ± 0.32 | 118.76 ± 0.84 | 21.84 ± 0.21 | 39.64 ± 0.32 | 132.81 ± 0.19 | 22.99 ± 0.23 |

RGRSF (A11-F) achieves the highest reported mean SCST CIDEr (133.32 ± 1.22) and SPICE (23.20 ± 0.16) among these configurations. Its SCST BLEU-4 is 40.25 ± 0.61. These are reported values from the paper; exact reproduction with the new confidence-0.3 extraction remains unverified.

## 10. Image inference, export and tests

Use a checkpoint with matching RelTR/CLIP provenance. Image inference extracts visual patches, relations and grounding online.

```powershell
& $py infer_image.py --root . --checkpoint $ck --image 'C:\images\example.jpg' --out-dir demo-output/example --device cuda
& $py export_model.py --checkpoint $ck --out-dir deployment/model
& $py -B -m unittest discover -s tests -v
```

The local source was checked with unit/synthetic integration tests, selected real checkpoints and small evaluation subsets. Reproducing every historical score on a clean installation remains unverified. Historical visual caches lack revision manifests, and historical last checkpoints were removed. One saved Frozen A11-F seed 49 evaluation references a different checkpoint hash from the currently stored best checkpoint. Preserve the original protocol and matching checkpoint when comparing results.

Verification on 2026-12-02 passed the 53-test suite, seven extractor regression cases after the revision fix, 21 CLI help checks, launcher graph-path checks, and a real offline CLIP extraction on one synthetic image. Three existing A11 seed-49 checkpoints loaded strictly and produced finite eval outputs. Verification used Python 3.14.6, PyTorch 2.11.0+cu128 and temporary Transformers 5.25.0 dependencies; requirements retain the recorded Transformers 5.15.1 pin. Full training and full test evaluation were not rerun.

## License

Project-authored code is licensed under the [MIT License](LICENSE). RelTR and code derived from DETR retain their upstream copyright notices and licensing terms. Datasets and pretrained weights follow their publishers' terms.
