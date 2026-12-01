# S1 · OPTIMISE — thời gian thực sự đi đâu?

GPU: **RTX 3050 6GB Laptop** (sm_86), Windows 11, cắm sạc. Mỗi tag = đúng một thay đổi, một commit chứa cả code và
`results/s1/bench_<tag>.json`. Bench FROZEN đo: train 1 epoch (10k ảnh), infer 2k ảnh (cold = build + load + batch đầu,
rồi lượt 2 đo từng batch), và so dự đoán với bản tham chiếu fp32 (cần ≥ 98%).

## Tổng hợp (`python run.py s1 report`)

| Tag | Commit | Train img/s | Infer img/s | Infer × | Batch | p95 ms/batch | Cold s | Agree | Loss tail | Kết luận |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | `c46b273` | 418 | 949 | 1.00 | 16 | 10.85 | 0.25 | 1.000 | 1.904 | — |
| workers-4 | `cd97599` | 271 | **93** | 0.10 | 16 | 11.19 | **20.84** | 1.000 | 1.911 | **không giúp → hoàn tác** |
| gpu-prep | `945d1f4` | 699 | 2150 | 2.27 | 16 | 8.55 | 0.25 | 0.997 | 1.824 | giữ |
| no-item-sync | `0f30998` | 729 | 2070 | 2.18 | 16 | 9.14 | 0.25 | 0.997 | 1.877 | giữ (lợi nhỏ) |
| amp-fp16 (b16) | `88bc26c` | 558 | 1622 | 1.71 | 16 | 12.59 | 0.24 | 0.996 | 1.920 | **không giúp → hoàn tác** |
| infer-batch-256 | `3f10409` | 653 | 5793 | 6.11 | 256 | 26.70 | 0.29 | 0.997 | 1.845 | giữ |
| amp-infer | `3b8ab62` | 566 | 7428 | 7.83 | 256 | 16.32 | 0.54 | 0.995 | 1.819 | giữ |
| **channels-last** | `7f61a64` | 720 | **8855** | **9.33** | 256 | 12.74 | 0.47 | 1.000 | 1.836 | **export** |
| infer-batch-64 | `7594644` | 750 | 8742 | 9.21 | 64 | **7.30** | 0.47 | 0.993 | 1.858 | điểm đo cho SLO ở S3 |

Lưu ý về train: từ `no-item-sync` trở đi code train **không đổi**, nhưng train dao động 566–750 img/s giữa các lần chạy
(±15%) — GPU laptop thay đổi xung theo nhiệt độ. Vì vậy tôi chỉ kết luận về train khi chênh lệch lớn hơn mức dao động này.

## Từng bước

### baseline — đo trước khi sửa
- **Profile** (`profile_baseline_summary.json`): mỗi bước train **chờ dữ liệu 8.5 ms**, **move+compute 34.6 ms**.
- Nhưng bảng profiler cho thấy GPU thật sự chỉ bận **394 ms CUDA cho 35 bước ≈ 11 ms/bước**, trong khi CPU tốn ~43 ms/bước.
  → Phần "compute" 34.6 ms chủ yếu là **CPU gửi kernel** (Python + hàng trăm kernel nhỏ cho batch 16), GPU ngồi chờ.
- Infer: 2.11 s cho 2000 ảnh, trong đó tổng thời gian GPU-step chỉ 1.06 s → **một nửa thời gian infer là PIL trong loader**.
- **Chẩn đoán:** hai nút thắt đều ở CPU: (1) tiền xử lý PIL từng ảnh, (2) chi phí gửi kernel ở batch nhỏ. GPU chưa phải nút thắt.

### workers-4 — thử song song hóa tiền xử lý (KHÔNG GIÚP)
- **Nút thắt nhắm tới:** 8.5 ms chờ dữ liệu → dùng 4 process DataLoader để chạy PIL song song.
- **Đổi:** `NUM_WORKERS = 0 → 4`.
- **Trước → sau:** train 418 → **271 img/s** (chậm 35%), infer 949 → **93 img/s** (chậm 10×), cold 0.25 → **20.8 s**.
- **Vì sao:** Windows dùng `spawn` — mỗi lần bắt đầu duyệt loader, 4 process con khởi động Python mới, **import lại torch**
  và nhận bản pickle của dataset. Không có `persistent_workers`, việc này lặp lại ở mỗi lượt duyệt: lúc train, lúc lấy
  batch đầu (cold), và lượt infer đo thời gian. Infer chỉ có 125 batch nhỏ nên chi phí khởi động vài giây lớn hơn hẳn phần
  việc được chia. Đây chính là bài học của S2 (processes chỉ đáng khi việc lớn hơn nhiều so với chi phí spawn).
  Đúng cách là bỏ việc tiền xử lý khỏi CPU (bước sau). Hoàn tác ở `e529abe`.

### gpu-prep — đưa tiền xử lý lên GPU
- **Nút thắt:** PIL resize + ToTensor + Normalize từng ảnh trên CPU (8.5 ms/bước train, ~1 s trên 2.1 s infer).
- **Đổi:** Dataset trả ảnh **uint8 3×32×32** nguyên bản; model (`ParcelNet`, subclass ResNet-18) tự `interpolate` lên 64×64,
  làm tròn như PIL, normalize trên GPU. mean/std là buffer không lưu trong `state_dict`, nên checkpoint vẫn có đúng khóa của
  ResNet-18 để bản tham chiếu fp32 nạp được.
- **Trước → sau:** chờ dữ liệu **8.5 → 0.5 ms/bước**; train 418 → **699** (1.67×); infer 949 → **2150** (2.27×); agreement 0.997.
- **Vì sao:** CPU không còn chạy PIL cho 12k ảnh; dữ liệu qua PCIe là 3 KB/ảnh (uint8 32×32) thay vì 48 KB (float32 64×64),
  nhỏ hơn 16×; resize cả batch trên GPU là vài kernel song song. Profile sau khi sửa: move+compute vẫn **31.1 ms** —
  nút thắt còn lại là chi phí gửi kernel.

### no-item-sync — bỏ đồng bộ CPU↔GPU mỗi bước
- **Nút thắt:** `loss.item()` mỗi bước buộc CPU chờ GPU xong (625 lần/epoch), phá việc CPU chạy trước GPU.
- **Đổi:** giữ loss trên GPU (`detach()`), chỉ đồng bộ mỗi 100 bước khi in log và một lần ở cuối.
- **Trước → sau:** train 699 → **729** (+4%); infer không đổi (code infer không đổi; 2150 vs 2070 là nhiễu).
- **Vì sao lợi nhỏ:** GPU chỉ bận ~11 ms/bước còn CPU gửi kernel ~30 ms/bước → GPU hầu như luôn xong trước khi CPU cần
  `.item()`, nên chờ đồng bộ rất ngắn. Bỏ sync chỉ có lợi lớn khi GPU là bên chậm hơn.

### amp-fp16 ở batch 16 — tensor core (KHÔNG GIÚP)
- **Nút thắt nhắm tới:** tính toán fp32; RTX 3050 có tensor core fp16.
- **Đổi:** train `autocast(fp16)` + `GradScaler`; infer `autocast(fp16)`.
- **Trước → sau:** train 729 → **558** (−23%); infer 2070 → **1622** (−22%), p95 9.1 → 12.6 ms. Agreement 0.996, loss 1.92 (≤ 1.15× baseline).
- **Vì sao:** sai nút thắt. Ở batch 16 GPU chỉ bận ~1/3 thời gian; thứ chậm là **số kernel CPU phải gửi**. Autocast **thêm**
  kernel ép kiểu fp32↔fp16 quanh mỗi layer; GradScaler thêm kernel scale/unscale/kiểm tra inf. Nhiều kernel hơn + phần
  tính vốn đã không phải nút thắt → chậm hơn. Hoàn tác ở `b7c8e29`. (AMP được dùng lại cho infer sau khi batch đủ lớn.)

### infer-batch-256 — chia đều chi phí gửi kernel
- **Nút thắt:** infer batch 16 tốn ~6.5 ms/batch dù GPU gần như rảnh — chi phí cố định mỗi lần gọi model.
- **Đổi:** `INFER_BATCH = 16 → 256`.
- **Trước → sau:** infer 2070 → **5793 img/s** (6.11× baseline); **p95 mỗi batch 9.1 → 26.7 ms**.
- **Vì sao:** cùng chi phí gửi kernel giờ chia cho 256 ảnh thay vì 16, và lần đầu GPU có đủ việc để bận. Cái giá là độ trễ
  mỗi batch tăng ~3×: throughput và latency đi ngược nhau.

### amp-infer — fp16 khi GPU đã là nút thắt
- **Nút thắt:** ở batch 256 GPU giờ mới là bên bận (26 ms/batch).
- **Đổi:** `autocast(fp16)` chỉ cho `infer_step` (train giữ fp32).
- **Trước → sau:** infer 5793 → **7428** (7.83×), p95 26.7 → **16.3 ms**; agreement 0.995.
- **Vì sao:** khác hẳn lần amp-fp16 ở batch 16: giờ phần tính toán chiếm phần lớn thời gian, nên tensor core fp16 (matmul đo
  được 6.6 vs 3.8 TFLOPS fp32) và dữ liệu nhỏ đi một nửa thực sự rút ngắn batch. **Cùng một thay đổi, có giúp hay không tùy
  nút thắt đang ở đâu.**

### channels-last — layout cho tensor core
- **Đổi:** `prepare_for_inference` chuyển model sang `memory_format=torch.channels_last` (NHWC).
- **Trước → sau:** infer 7428 → **8855** (9.33×), p95 16.3 → **12.7 ms**; agreement 1.000.
- **Vì sao:** kernel convolution fp16 dùng tensor core của cuDNN đọc dữ liệu theo NHWC; với NCHW nó phải chuyển layout trước
  mỗi conv. Chỉ có tác dụng vì đã ở fp16 — đúng như gợi ý "channels_last chỉ có lợi khi đã dùng fp16".

### infer-batch-64 — điểm đo cho SLO (không phải để nhanh hơn)
- **Mục đích:** S3 cần biết đánh đổi throughput/latency khi phục vụ thật.
- **Kết quả:** batch 64: **8742 img/s, p95 7.3 ms**; batch 256: 8855 img/s, p95 12.7 ms. Từ 64 lên 256 chỉ được thêm 1.3%
  throughput nhưng p95 tăng 75%. → Phục vụ thật nên dùng batch động tối đa 64 (S3).

## Tag export và lý do

`python run.py s1 export --tag channels-last` → `results/s1.json`: **X_gpu = 8855 img/s, batch 256, p95 12.7 ms, T_cold = 0.47 s**.
Chọn tag có throughput infer cao nhất, agreement 1.000, loss tail 1.836 (tốt hơn baseline 1.904). Train tốt nhất đo được
750 img/s = 1.79× baseline.

## Ba câu tự kiểm

1. **Chỉ được sửa một thứ:** đưa tiền xử lý lên GPU (`gpu-prep`). Profile baseline cho thấy 8.5 ms/bước chờ dữ liệu và
   một nửa thời gian infer nằm trong loader; đây là thay đổi duy nhất cải thiện cả train (1.67×) lẫn infer (2.27×). Nhưng
   nếu chỉ tính infer, batch lớn hơn (`infer-batch-256`) cho nhiều nhất (6.1×) — profile/bảng kernel cho biết điều đó: GPU
   chỉ bận ~1/3 thời gian ở batch 16.
2. **Throughput tăng thì p95?** Tăng batch làm throughput tăng nhưng p95 mỗi batch cũng tăng: batch 16 → 256 (fp32):
   2070 → 5793 img/s, p95 9.1 → 26.7 ms. fp16 + channels_last kéo p95 về 12.7 ms. Với dịch vụ SLO 200 ms ở S3, tôi chọn
   **batch động tối đa 64**: p95 7.3 ms, throughput gần bằng batch 256, chừa phần lớn ngân sách 200 ms cho mạng và hàng đợi.
3. **Cold start:** bench đo **0.47 s** = dựng model + nạp weights + chuyển lên GPU + batch đầu (fp16, channels_last).
   Con số này **không** gồm import torch và khởi tạo CUDA vì cùng tiến trình đã train trước đó. Đo riêng một tiến trình mới
   (S3, `submission/s3/measurements_s3.txt`): import torch 2.42 s + CUDA context 0.13 s + nạp/chuẩn bị/batch đầu 2.98 s = **5.5 s**.
   `workers-4` cho thấy cold có thể lên 20.8 s chỉ vì DataLoader spawn process. `torch.compile` tôi không thử: trên Windows
   cần Triton, và nó sẽ cộng thêm thời gian biên dịch vào cold start.
