# RGRSF: Hợp nhất đặc trưng ngữ nghĩa quan hệ có định hướng theo vùng ảnh cho chú thích ảnh dựa trên Transformer

[English](README.md)

RGRSF sinh chú thích tiếng Anh bằng patch CLIP, ngữ nghĩa quan hệ từ RelTR, GNN và Transformer Decoder. Pipeline chạy theo thứ tự ảnh gốc → đặc trưng thị giác → embedding nhãn → bộ ba quan hệ/bbox → graph và grounding → CE → SCST → đánh giá.

## Cấu hình mô hình

| Cấu hình | ID dòng lệnh/checkpoint | GNN | Hợp nhất | Định hướng không gian |
|---|---|---|---|---|
| Baseline | B0 | Không | Không | Không áp dụng |
| Graph-only | B1 | Có | Không | Không áp dụng |
| GConcat | B2 | Có | Ghép nối | Không áp dụng |
| GOneF | B3 | Có | Một chiều | Không |
| BiDirF | A00 | Không | Hai chiều | Không |
| SBiF | A01 | Không | Hai chiều | Có |
| GBiF | A10 | Có | Hai chiều | Không |
| GSBiF | A11 | Có | Hai chiều | Có |

Tên hiển thị trong báo cáo theo bảng trên. Python/PowerShell tiếp tục nhận ID để tương thích checkpoint. Ví dụ `--variant A11` chọn GSBiF, cấu hình RGRSF đầy đủ. ID lịch sử B4 tương đương kiến trúc GBiF/A10 và được gộp vào A10 trong so sánh tám mô hình. GOneF dùng truy vấn visual đọc semantic theo một chiều. Graph-only vẫn chứa đặc trưng vùng ảnh trong token graph. Spatial guidance là attention bias theo grounding vùng ảnh–patch. Khi tắt bias, graph vẫn giữ thông tin vùng và hình học.

## Cấu trúc mã nguồn

| Vị trí | Vai trò |
|---|---|
| `grsf/` | Mô hình, dataset, sampling, inference, trực quan hóa |
| `grsf_extract/` | Xây graph, bbox transform, grounding mask |
| `grsf_eval/` | Giải mã, loader đánh giá, metric, cài SPICE |
| Script Python ở gốc | Tiền xử lý và các workflow huấn luyện/đánh giá |
| `launchers/` | Ba launcher PowerShell tổng |
| `tests/` | Unit test và tích hợp dữ liệu giả |
| `RelTR/` | Mã bên thứ ba phục vụ trích xuất |

Gói source loại dữ liệu, cache, checkpoint, kết quả lớn, archive và docs. Tên runtime grsf, graph_v2, caption_vocab_v2.json được giữ để khớp checkpoint và manifest.

## 1. Môi trường

Chạy từ gốc repo. Nếu đã có source thì bắt đầu từ tạo venv. URL repo hiện còn dùng cách viết RGVRF trước đây.

```powershell
git clone https://github.com/reawyn06/rgvrf-image-captioning.git RGRSF
Set-Location .\RGRSF
py -3.14 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
java -version
```

Requirements ghi nhận Python 3.14, PyTorch 2.11.0 CUDA 12.8. Kiểm tra GPU trước khi chạy full. Môi trường cài mới trên máy khác chưa được xác minh. Dùng môi trường dự án với tích hợp RelTR đi kèm.

Java phục vụ PTB tokenizer/METEOR. Full metric cần thêm tài nguyên SPICE. Các đánh giá full đã ghi nhận dùng Java 8 tương thích.

```powershell
# $env:GRSF_JAVA = 'C:\path\to\java.exe'
& $py check_eval.py --metrics core
& $py check_eval.py --download-spice --metrics full
```

## 2. Dữ liệu và pretrained

Dùng MS-COCO 2014 theo Karpathy split. Train gồm train/restval với 113.287 ảnh, validation/test mỗi tập 5.000. Danh sách caption logic ở Karpathy JSON, annotation COCO chính thức dùng cho danh sách ảnh vật lý.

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

### Clone RelTR

Repo RelTR chính thức cung cấp mã và liên kết checkpoint pretrained Visual Genome. Tải trọng số tại hướng dẫn upstream, đặt vào RelTR/ckpt/checkpoint0149.pth trước khi kiểm tra hash. Nếu bộ source đã có RelTR, lệnh dưới dùng thư mục hiện có. [Repo và hướng dẫn pretrained RelTR](https://github.com/yrcong/RelTR#2-usage)

```powershell
if (-not (Test-Path .\RelTR)) {
    git clone https://github.com/yrcong/RelTR.git RelTR
    if ($LASTEXITCODE -ne 0) { throw 'RelTR clone failed' }
}
if (-not (Test-Path .\RelTR\models\reltr.py)) { throw 'Incomplete RelTR source directory' }
Get-FileHash .\RelTR\models\reltr.py -Algorithm SHA256
Get-FileHash .\RelTR\ckpt\checkpoint0149.pth -Algorithm SHA256
```

Với checkout RelTR riêng, ghi commit bằng `git -C RelTR rev-parse HEAD`. Checkpoint thí nghiệm ràng buộc hash mã models/reltr.py và hash trọng số. Đánh giá lại run cũ cần đúng mã/trọng số đó. Revision upstream mới có thể thay fingerprint. Tải COCO/Karpathy/pretrained từ nhà phát hành, giữ hash và điều khoản sử dụng tương ứng.

## 3. Xử lý thị giác

CLIP ViT-B/16 nhận RGB, resize cạnh ngắn 224, center crop 224, lưới 14×14. Lấy last hidden state, bỏ CLS để có tensor (196, 768). Thay chuỗi revision bằng commit Hugging Face của openai/clip-vit-base-patch16 và dùng cùng commit cho embedding nhãn.

```powershell
$clipRevision = 'REPLACE_WITH_THE_RESOLVED_CLIP_COMMIT'
& $py extract_visual_features_coco2014.py --root . --backbone clip --revision $clipRevision --device cuda --batch-size 32 --splits val2014 train2014
if ($LASTEXITCODE -ne 0) { throw 'Visual extraction incomplete' }
```

Đầu ra là features/visual_clip/<physical_split>/<image_id>.pt. Có thể dùng --backbone vit để tạo features/visual/, nhưng RGRSF sử dụng CLIP. --splits val2014 chọn thư mục ảnh vật lý chứa các ảnh thuộc nhiều split Karpathy.

Manifest ghi revision đã resolve, cấu hình model/processor, phiên bản thư viện, device, batch size. Mỗi split ghi hash annotation. Cache chỉ bỏ qua sau khi tải được tensor đúng shape/kiểu và không có NaN/Inf. Lỗi ghi report_<split>.json và lượt chưa đầy đủ trả mã khác 0. Cache lịch sử thiếu manifest cần tạo lại với --output-root riêng. Trainer đọc features/visual_clip, nên dùng project root độc lập cho một lần tái lập hoàn chỉnh bằng cache mới.

## 4. Embedding nhãn và vocabulary

Mã hóa nhãn object/predicate bằng cùng CLIP revision. Từ vựng caption chỉ dùng train/restval, tần suất tối thiểu 5.

```powershell
& $py build_label_vocab.py --root . --model openai/clip-vit-base-patch16 --revision $clipRevision --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Label vocabulary failed' }
& $py prepare_caption_vocab.py --root . --min-count 5
if ($LASTEXITCODE -ne 0) { throw 'Caption vocabulary failed' }
```

Đầu ra là features/reltr_label_clip_vocab_v2.pt và data/caption_vocab_v2.json, dùng chung giữa các variant/seed.

## 5. Xử lý đồ thị cảnh

### 5.1. RelTR dự đoán quan hệ và bbox

Dự đoán subject–predicate–object kèm bbox subject/object. Cấu hình threshold 0,25, top-k 30, xếp hạng theo tích xác suất subject, object, predicate.

```powershell
& $py extract_reltr.py --root . --checkpoint RelTR/ckpt/checkpoint0149.pth --threshold 0.25 --top-k 30 --splits train val test --device cuda
if ($LASTEXITCODE -ne 0) { throw 'RelTR extraction failed' }
```

Raw record/manifest nằm tại data/reltr_v2/full/train, val, test. Extractor kiểm tra fingerprint khi dùng lại đầu ra. Thử ít ảnh bằng --limit N sẽ ghi thư mục pilot riêng. Graph full sử dụng extraction full.

### 5.2. Xây graph và grounding

Gộp occurrence cùng nhãn với IoU 0,5, giữ thứ tự subject/object của cạnh. Biến đổi bbox gốc sang hệ crop CLIP để tính overlap với patch. Graph rỗng và bbox ngoài crop giữ quy tắc null token/zero mask.

```powershell
foreach ($split in 'train','val','test') {
    & $py build_graph.py --root . --raw-dir "data/reltr_v2/full/$split" --merge-iou 0.5 --clip-preprocess hf_shortest224_center224
    if ($LASTEXITCODE -ne 0) { throw "Graph build failed for $split" }
}
```

Lệnh in đường dẫn features/graph_v2/<fingerprint>/<split>. Ghi lại ba đường dẫn thật, kiểm tra manifest.json và summary.json. Train cần 113.287 ảnh, validation/test mỗi tập 5.000. Fingerprint phụ thuộc cấu hình, nội dung split và mã nguồn, có thể khác launcher lịch sử.

## 6. Huấn luyện

### 6.1. Cấu hình chung

Thay ba fingerprint bằng đầu ra builder. Chọn ID và seed theo bảng. Lặp từng variant với 49, 206, 1404. Mỗi lệnh cần thành công trước bước phụ thuộc.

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

Suite dùng một caption/ảnh/epoch, batch 8, accumulation 2, workers 2, AdamW LR 1e-4 cố định, CE tối đa 40 epoch và patience 10. Mặc định hidden 768, 8 head, 2 tầng GNN, 3 tầng decoder, dropout 0,1. Lệnh ở đây chỉ định cấu hình suite, khác một số default entrypoint.

### 6.2. CE end-to-end

```powershell
& $py train_grsf.py @common --run-dir "runs/ce/$tag" --epochs 40 --patience 10 --min-delta 0
if ($LASTEXITCODE -ne 0) { throw 'CE training failed' }
```

Chọn best_val_cider.pt theo CIDEr validation. best_val_ce.pt ghi mốc CE loss, last.pt phục vụ resume theo epoch.

### 6.3. Pretrain predicate

Dự đoán pseudo-label predicate RelTR, che đầu vào predicate trên mọi cạnh kể cả cạnh song song và đảo chiều. Chọn best_predicate.pt theo CE predicate validation thấp nhất.

```powershell
& $py train_grsf_frozen.py @common --run-dir "runs/predicate/$tag" --pretrain-epochs 5
if ($LASTEXITCODE -ne 0) { throw 'Predicate pretraining failed' }
```

Frozen suite năm variant pretrain A11/GSBiF một lần mỗi seed rồi dùng lại bốn khối node, geometry, edge, GNN tương thích cho A10/A11/B1/B2/B3. Ví dụ đang chọn A11. Với variant khác theo suite, dùng checkpoint predicate A11 cùng seed.

### 6.4. CE với GNN đóng băng

```powershell
$gnn = "runs/predicate/$tag/best_predicate.pt"
& $py train_grsf_frozen.py @common --frozen-gnn $gnn --run-dir "runs/frozen/$tag" --epochs 40 --patience 10 --min-delta 0
if ($LASTEXITCODE -ne 0) { throw 'Frozen CE failed' }
```

Bốn khối pretrained được đóng băng và giữ eval, caption stage nhận embedding predicate thật trở lại. Baseline/BiDirF/SBiF không có GNN và dùng run CE đối chứng tương ứng. Các dòng đó trong bảng Frozen workbook là đối chứng dùng chung.

### 6.5. SCST hai nhánh

Chọn checkpoint CE đúng variant, seed và nhánh. SCST kế thừa model/vocab, dùng reward CIDEr-D và CE anchor 1,0. Giữ LR 1e-5, tối đa 5 epoch, patience 2.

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

### 6.6. Launcher tổng

Launcher trỏ đến suite/fingerprint graph lịch sử. Dùng Python tường minh phía trên hoặc cấu hình lại đường dẫn graph launcher cho các manifest vừa tạo.

```powershell
.\launchers\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Train -Variants A11 -Seeds 49,206,1404 -Resume -Python $py
.\launchers\Run_GRSF_Frozen_5Epoch_3Seeds.ps1 -Stage Train -Variants A11 -Seeds 49,206,1404 -Resume -Python $py
.\launchers\Run_GRSF_SCST_EndToEnd_3Seeds.ps1 -Variants A11 -Seeds 49,206,1404 -Python $py
.\launchers\Run_GRSF_SCST_EndToEnd_3Seeds.ps1 -Frozen -Variants A11 -Seeds 49,206,1404 -Python $py
```

CE/Frozen có -Stage Train/Evaluate/Both, split và metric. CE hỗ trợ cider/core/full, Frozen hỗ trợ core/full. SCST có -Frozen, -CeRoot, -CheckpointName, -OutputRoot. Run SCST hoàn tất được bỏ qua trước khi yêu cầu CE checkpoint.

## 7. Resume

Thêm --resume vào đúng lệnh CE/Frozen/SCST khi còn last.pt tương thích. Giữ đường dẫn run, cấu hình gốc. Kiểm tra source/provenance trước khi khôi phục optimizer, early stopping, epoch, RNG và scheduler nếu có. Mapping đổi tên chỉ chấp nhận các cặp hash đã ghi nhận.

Pretrain predicate chưa hỗ trợ resume. Run lịch sử đã xóa last.pt vẫn dùng best checkpoint phù hợp cho đánh giá/inference. Thí nghiệm mới dùng thư mục mới. Đầu ra Evaluate có sẵn phải khớp protocol hoặc chọn đường dẫn khác. Launcher Evaluate có -EvalTag cho bộ kết quả riêng.

## 8. Đánh giá và tổng hợp

Chọn cấu hình trên validation rồi đánh giá test. Giao thức full dùng Karpathy test, beam 2, length penalty 0,8, tối đa 31 token sinh gồm EOS.

```powershell
$stage = 'scst_frozen' # ce, frozen, scst, scst_frozen
$ck = "runs/$stage/$tag/best_val_cider.pt"
& $py evaluate_grsf.py --root . --checkpoint $ck --graph-dir $test --split test --metrics full --num-beams 2 --length-penalty 0.8 --max-tokens 31 --batch-size 8 --device cuda --out-dir "results/$stage/${tag}_test"
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
```

Profile cider chỉ tính CIDEr, core thêm BLEU-1..4/METEOR/ROUGE-L, full thêm SPICE. Đầu ra gồm protocol.json, metrics.json, predictions.json, references.json, per_image.json.

Lặp đánh giá từng seed/variant trong cùng stage rồi tổng hợp các protocol tương thích.

```powershell
& $py summarize_experiments.py --inputs "results/$stage/*_test/metrics.json" --out-dir "results/summary_$stage"
if ($LASTEXITCODE -ne 0) { throw 'Aggregation failed' }
```

Giữ điểm từng seed và mean/độ lệch chuẩn mẫu ddof=1. Báo cáo ba seed cần đủ ba run. JSON dùng thang gốc, bảng trình bày phía dưới nhân tất cả metric với 100.

## 9. Kết quả đã ghi nhận

Nguồn là workbook người dùng cung cấp **Kết quả GRSF.xlsx**, sheet **Kết quả GRSF Mean STD**. Các giá trị mean/SD được chép từ bốn khối tổng hợp, đổi tên mô hình theo bảng cấu hình. Cả tám metric dùng **thang gốc nhân 100** như workbook. Ví dụ CIDEr 133,32 tương ứng CIDEr gốc 1,3332.

Ba seed là 49, 206, 1404. Độ lệch chuẩn dùng mẫu ddof=1. Sheet per-seed chứa chi tiết, đã đối chiếu các dòng có sẵn với bảng mean/SD trong sai số làm tròn hiển thị. Baseline, BiDirF, SBiF là đối chứng không có GNN và được dùng chung trong bảng Frozen. Các số này là kết quả đã lưu, không có đánh giá mới được chạy để điền bảng.

Protocol hiện có ghi Karpathy test 5.000 ảnh, beam 2, length penalty 0,8, tối đa 31 token sinh. Tái lập từng dòng cần protocol và hash checkpoint khớp.

### CE end-to-end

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

### SCST end-to-end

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

### CE với GNN đóng băng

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

### SCST với GNN đóng băng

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


## 10. Inference, export và kiểm thử

Inference tự trích xuất patch/quan hệ/grounding, cần checkpoint có provenance RelTR/CLIP phù hợp.

```powershell
& $py infer_image.py --root . --checkpoint $ck --image 'C:\images\example.jpg' --out-dir demo-output/example --device cuda
& $py export_model.py --checkpoint $ck --out-dir deployment/model
& $py -B -m unittest discover -s tests -v
```

Đã kiểm tra source bằng unit test, tích hợp dữ liệu giả, checkpoint mẫu và subset nhỏ. Chưa xác minh tái tạo toàn bộ số liệu trên môi trường cài mới. Cache visual lịch sử thiếu manifest revision, last.pt đã xóa. Một kết quả Frozen GSBiF/A11 seed 49 ghi hash khác checkpoint hiện lưu. Khi so sánh cần protocol gốc và checkpoint tương ứng.

## Giấy phép

Mã dự án dùng [MIT License](LICENSE). RelTR và mã kế thừa DETR giữ bản quyền/điều khoản upstream. Dữ liệu và pretrained tuân theo nhà phát hành.
