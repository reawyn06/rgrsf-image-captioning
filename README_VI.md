# RGRSF: Hợp nhất đặc trưng ngữ nghĩa quan hệ có định hướng theo vùng ảnh cho chú thích ảnh dựa trên Transformer

[English](README.md)

RGRSF sinh chú thích tiếng Anh bằng patch CLIP, ngữ nghĩa quan hệ từ RelTR, GNN và Transformer Decoder. Pipeline chạy theo thứ tự ảnh gốc → đặc trưng thị giác → embedding nhãn → bộ ba quan hệ/bbox → graph và grounding → CE → SCST → đánh giá.

## Cấu hình mô hình

Tên cấu hình dưới đây theo Bảng 2 của bài báo.

| Cấu hình | Truyền thông điệp GNN | Định hướng vùng ảnh | Chiến lược sử dụng đặc trưng |
|---|---|---|---|
| A00 | Không | Không | Chú ý chéo hai chiều |
| A01 | Không | Có | Chú ý chéo hai chiều |
| A10 | Có | Không | Chú ý chéo hai chiều |
| A11 | Có | Có | Chú ý chéo hai chiều có định hướng vùng ảnh |
| B0 | Không | Không áp dụng | Visual-only, chuỗi patch |
| B1 | Có | Không áp dụng | Triplet-only, gồm ngữ nghĩa nhãn, đặc trưng vùng và hình học |
| B2 | Có | Không áp dụng | Ghép chuỗi patch và chuỗi token bộ ba |
| B3 | Có | Không | Một chiều, patch truy xuất token bộ ba |

**J** là huấn luyện GNN đồng thời. **F** là pretrain predicate rồi đóng băng. **RGRSF tương ứng A11-F**. A00, A01 và B0 là các đối chứng chung. Năm cấu hình có GNN đều có biến thể J và F, tạo thành 13 cấu hình trong Bảng 4.

Lệnh `--variant` nhận ID gốc. Ví dụ `train_grsf.py --variant A11` huấn luyện A11-J, còn `train_grsf_frozen.py --variant A11 --frozen-gnn ...` huấn luyện A11-F. Chọn trainer SCST tương ứng với mỗi nhánh. B4 được giữ để tương thích như bí danh kiến trúc A10 và được loại khỏi sweep báo cáo.

Tắt định hướng chỉ tắt attention bias, token bộ ba vẫn giữ đặc trưng vùng và hình học. B3 cập nhật nhánh thị giác bằng chú ý một chiều, bộ nhớ decoder vẫn gồm cả chuỗi token bộ ba.

## Phạm vi thí nghiệm theo báo cáo

Triển khai đối chiếu Mục 3 và 4.2 của RGRSF_TAIMMA_v2_Vi-En.pdf. Cấu hình RGRSF đề xuất là **A11-F**. J là huấn luyện đồng thời, F là pretrain predicate rồi đóng băng. Có 13 cấu hình gồm ba đối chứng chung A00/A01/B0 và A10-J/F, A11-J/F, B1-J/F, B2-J/F, B3-J/F. CLI nhận ID gốc, trainer quyết định nhánh J hoặc F. B4 tương đương kiến trúc A10 và được bỏ khỏi sweep mặc định.

| Thành phần | Thiết lập báo cáo |
|---|---|
| Encoder ảnh và nhãn | CLIP ViT-B/16 đóng băng, 196 x 768 patch, embedding nhãn 512 chiều |
| Đồ thị cảnh | RelTR ResNet-50, checkpoint0149.pth, confidence 0,3, top-k 30, merge IoU 0,5 |
| Encoder quan hệ | GNN có hướng hai tầng, dropout 0,1, sáu phép chiếu 128 chiều cho token bộ ba |
| Fusion và decoder | Hidden 768, tám head, grounding bias mềm hai chiều, ba tầng decoder, FFN 3072, chia sẻ trọng số embedding/output |
| CE | AdamW LR 1e-4, weight decay 0,01, tối đa 40 epoch, patience 10, min_delta 0, batch 8, accumulation 2, workers 2, không scheduler |
| Frozen GNN | Pretrain predicate năm epoch; chọn CE predicate validation thấp nhất; bốn khối giữ frozen/eval khi CE và SCST |
| SCST | AdamW LR 1e-5, weight decay 0,01, tối đa năm epoch, patience 2, CE anchor 1,0, batch 8, accumulation 2 |
| Chọn checkpoint | CIDEr validation cao nhất, SCST có ứng viên checkpoint CE ở epoch 0 |
| Giải mã test | Beam 2, length penalty 0,8, 31 token sinh gồm EOS |
| Báo cáo | Seed 49/206/1404, mean và độ lệch chuẩn mẫu ddof=1 |

Manifest RelTR lịch sử trên máy dùng confidence 0,25, trong khi báo cáo ghi 0,3. Default và lệnh trích xuất mới dùng 0,3. Manifest, trọng số, kết quả cũ giữ provenance gốc. Nếu raw cache hiện chứa record 0,25, tạo lại 0,3 trong project/data root riêng. Chưa xác minh tái tạo đúng số liệu báo cáo cho đến khi đối soát khác biệt này. Kết quả cũ tiếp tục được nhận diện theo cấu hình thực tế đã lưu.

Các phép tính graph, triplet, fusion, decoder và SCST cốt lõi được giữ trong model. Trường cấu hình tùy chọn lịch sử còn được đọc để tương thích checkpoint. Entrypoint region-validation riêng, planner thí nghiệm và script dự đoán cũ đã được loại vì đã có workflow tổng và evaluator thay thế.

## Cấu trúc mã nguồn

| Vị trí | Vai trò |
|---|---|
| `grsf/` | Mô hình, dataset, sampling, inference, trực quan hóa |
| `grsf_extract/` | Xây graph, bbox transform, grounding mask |
| `grsf_eval/` | Giải mã, loader đánh giá, metric, cài SPICE |
| Script Python ở gốc | Tiền xử lý và các workflow huấn luyện/đánh giá |
| `launchers/` | Bốn launcher PowerShell tổng |
| `tests/` | Unit test và tích hợp dữ liệu giả |
| `RelTR/` | Mã bên thứ ba phục vụ trích xuất |

Gói source loại dữ liệu, cache, checkpoint, kết quả lớn, archive và docs. Tên runtime grsf, graph_v2, caption_vocab_v2.json được giữ để khớp checkpoint và manifest.

## 1. Môi trường

Chạy từ gốc repo. Nếu đã có source thì bắt đầu từ tạo venv. URL repo hiện còn dùng cách viết RGVRF trước đây.

```powershell
git clone --recurse-submodules https://github.com/reawyn06/rgvrf-image-captioning.git RGRSF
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
if (Test-Path .\.gitmodules) {
    git submodule update --init RelTR
    if ($LASTEXITCODE -ne 0) { throw 'RelTR submodule initialization failed' }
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

Đầu ra là features/visual_clip/<physical_split>/<image_id>.pt. Pipeline thị giác sử dụng CLIP ViT-B/16 đóng băng. --splits val2014 chọn thư mục ảnh vật lý chứa các ảnh thuộc nhiều split Karpathy.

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

Dự đoán subject–predicate–object kèm bbox subject/object. Cấu hình threshold 0,3, top-k 30, xếp hạng theo tích xác suất subject, object, predicate.

```powershell
& $py extract_reltr.py --root . --checkpoint RelTR/ckpt/checkpoint0149.pth --threshold 0.3 --top-k 30 --splits train val test --device cuda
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

Suite dùng một caption/ảnh/epoch, batch 8, accumulation 2, workers 2, AdamW LR 1e-4 cố định, CE tối đa 40 epoch và patience 10. Mặc định hidden 768, 8 head, 2 tầng GNN, 3 tầng decoder, dropout 0,1. Default của trainer CE đã khớp cấu hình này trong báo cáo.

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

Frozen suite năm variant pretrain A11 một lần mỗi seed rồi dùng lại bốn khối node, geometry, edge, GNN tương thích cho A10/A11/B1/B2/B3. Ví dụ đang chọn A11. Với variant khác theo suite, dùng checkpoint predicate A11 cùng seed.

### 6.4. CE với GNN đóng băng

```powershell
$gnn = "runs/predicate/$tag/best_predicate.pt"
& $py train_grsf_frozen.py @common --frozen-gnn $gnn --run-dir "runs/frozen/$tag" --epochs 40 --patience 10 --min-delta 0
if ($LASTEXITCODE -ne 0) { throw 'Frozen CE failed' }
```

Bốn khối pretrained được đóng băng và giữ eval, caption stage nhận embedding predicate thật trở lại. A00/A01/B0 không có GNN và dùng run CE đối chứng tương ứng. Các dòng đó trong bảng Frozen workbook là đối chứng dùng chung.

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

Truyền -TrainGraph, -ValGraph, -TestGraph để chọn graph vừa tạo. Nếu bỏ qua, Python yêu cầu duy nhất một cache đầy đủ cho mỗi split. Đường dẫn suite được khai báo trong launcher.

```powershell
.\launchers\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Train -Variants A11 -Seeds 49,206,1404 -Resume -TrainGraph $train -ValGraph $val -Python $py
.\launchers\Run_GRSF_Frozen_5Epoch_3Seeds.ps1 -Stage Train -Variants A11 -Seeds 49,206,1404 -Resume -TrainGraph $train -ValGraph $val -Python $py
.\launchers\Run_GRSF_SCST_EndToEnd_3Seeds.ps1 -Variants A11 -Seeds 49,206,1404 -TrainGraph $train -ValGraph $val -Python $py
.\launchers\Run_GRSF_SCST_Frozen_3Seeds.ps1 -Variants A11 -Seeds 49,206,1404 -TrainGraph $train -ValGraph $val -Python $py
```

CE/Frozen có -Stage Train/Evaluate/Both, split và metric. CE hỗ trợ cider/core/full, Frozen hỗ trợ core/full. Launcher riêng Run_GRSF_SCST_Frozen_3Seeds.ps1 dùng mặc định suite Frozen CE, variant A10/A11/B1/B2/B3 và seed 49/206/1404. Launcher dùng chung triển khai SCST, tự resume last.pt và bỏ qua run hoàn tất. SCST có -Frozen, -CeRoot, -CheckpointName, -OutputRoot. Run SCST hoàn tất được bỏ qua trước khi yêu cầu CE checkpoint.

## 7. Resume

Thêm --resume vào đúng lệnh CE/Frozen/SCST khi còn last.pt tương thích. Giữ đường dẫn run, cấu hình gốc. Kiểm tra source/provenance trước khi khôi phục optimizer, early stopping, epoch, RNG và scheduler nếu có. Nếu thiếu mapping đổi tên lịch sử, resume khác source bị từ chối. Cấu hình khớp hoàn toàn vẫn được hỗ trợ.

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

## 9. Kết quả trong bài báo

Bảng dưới chép từ **Bảng 4, Mục 4.5** của `RGRSF_TAIMMA_v2_Vi-En.pdf`. Kết quả là **trung bình ± độ lệch chuẩn mẫu của ba seed 49, 206, 1404**, trên Karpathy test. B-4 là BLEU-4, C là CIDEr, S là SPICE. Cả ba metric dùng thang trình bày của bài báo, **nhân 100 so với điểm gốc trong JSON**.

Cột SCST phản ánh lựa chọn checkpoint trong các ứng viên gồm checkpoint CE tại epoch 0 và các epoch fine-tune. A00, A01, B0 được trình bày một lần như đối chứng chung. Số liệu được chép từ bài báo và giữ nguyên lưu ý provenance lịch sử đã nêu ở trên.

| Cấu hình | CE B-4 | CE C | CE S | SCST B-4 | SCST C | SCST S |
|---|---:|---:|---:|---:|---:|---:|
| A00 | 35,44 ± 0,43 | 118,84 ± 0,58 | 22,04 ± 0,24 | 39,77 ± 0,26 | 132,19 ± 0,37 | 22,92 ± 0,03 |
| A01 | 35,45 ± 0,53 | 118,88 ± 0,79 | 21,95 ± 0,09 | 40,01 ± 0,56 | 132,28 ± 0,69 | 22,87 ± 0,13 |
| A10-J | 35,30 ± 0,53 | 118,20 ± 0,77 | 21,84 ± 0,23 | 39,91 ± 0,13 | 131,83 ± 0,32 | 22,90 ± 0,08 |
| A10-F | 35,42 ± 0,04 | 118,44 ± 0,64 | 21,96 ± 0,05 | 40,03 ± 0,40 | 132,07 ± 1,31 | 23,02 ± 0,30 |
| A11-J | 35,04 ± 0,19 | 117,86 ± 0,65 | 21,66 ± 0,14 | 39,44 ± 0,38 | 130,97 ± 0,46 | 22,83 ± 0,08 |
| **A11-F (RGRSF)** | 35,48 ± 0,26 | 119,01 ± 0,83 | 21,90 ± 0,11 | 40,25 ± 0,61 | 133,32 ± 1,22 | 23,20 ± 0,16 |
| B0 | 34,68 ± 0,20 | 116,91 ± 0,70 | 21,71 ± 0,10 | 38,16 ± 0,21 | 127,71 ± 0,69 | 21,63 ± 0,14 |
| B1-J | 32,18 ± 0,48 | 106,37 ± 0,30 | 19,99 ± 0,20 | 36,82 ± 0,32 | 119,03 ± 0,63 | 20,74 ± 0,07 |
| B1-F | 32,52 ± 0,23 | 105,85 ± 0,62 | 19,89 ± 0,04 | 37,17 ± 0,38 | 118,84 ± 0,76 | 20,64 ± 0,22 |
| B2-J | 34,54 ± 0,43 | 116,09 ± 0,66 | 21,57 ± 0,07 | 39,46 ± 0,14 | 130,06 ± 0,31 | 22,65 ± 0,08 |
| B2-F | 35,15 ± 0,27 | 117,60 ± 0,48 | 21,70 ± 0,06 | 40,07 ± 0,12 | 131,58 ± 0,39 | 22,79 ± 0,09 |
| B3-J | 35,05 ± 0,22 | 117,94 ± 0,23 | 21,72 ± 0,07 | 39,67 ± 0,45 | 130,99 ± 0,23 | 23,01 ± 0,11 |
| B3-F | 35,40 ± 0,32 | 118,76 ± 0,84 | 21,84 ± 0,21 | 39,64 ± 0,32 | 132,81 ± 0,19 | 22,99 ± 0,23 |

RGRSF (A11-F) có CIDEr trung bình sau SCST cao nhất (133,32 ± 1,22) và SPICE cao nhất (23,20 ± 0,16) trong các cấu hình này. BLEU-4 sau SCST là 40,25 ± 0,61. Đây là số liệu được báo cáo trong bài; chưa xác minh tái tạo chính xác bằng lượt trích xuất mới với confidence 0,3.

## 10. Inference, export và kiểm thử

Inference tự trích xuất patch/quan hệ/grounding, cần checkpoint có provenance RelTR/CLIP phù hợp.

```powershell
& $py infer_image.py --root . --checkpoint $ck --image 'C:\images\example.jpg' --out-dir demo-output/example --device cuda
& $py export_model.py --checkpoint $ck --out-dir deployment/model
& $py -B -m unittest discover -s tests -v
```

Đã kiểm tra source bằng unit test, tích hợp dữ liệu giả, checkpoint mẫu và subset nhỏ. Chưa xác minh tái tạo toàn bộ số liệu trên môi trường cài mới. Cache visual lịch sử thiếu manifest revision, last.pt đã xóa. Một kết quả Frozen A11-F seed 49 ghi hash khác checkpoint hiện lưu. Khi so sánh cần protocol gốc và checkpoint tương ứng.

Kiểm tra ngày 02/12/2026 đạt bộ test tổng 53 ca, bảy ca extractor sau sửa revision, --help của 21 CLI, truyền đường dẫn graph qua launcher và CLIP thật trên một ảnh giả. Ba checkpoint A11 seed 49 nạp strict và forward eval hữu hạn. Môi trường kiểm tra dùng Python 3.14.6, PyTorch 2.11.0+cu128 và Transformers 5.25.0 trong thư mục dependency tạm; requirements giữ bản ghi Transformers 5.15.1. Chưa chạy lại full training hoặc full test.

## Giấy phép

Mã dự án dùng [MIT License](LICENSE). RelTR và mã kế thừa DETR giữ bản quyền/điều khoản upstream. Dữ liệu và pretrained tuân theo nhà phát hành.
