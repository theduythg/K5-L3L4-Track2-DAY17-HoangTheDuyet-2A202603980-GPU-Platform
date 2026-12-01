# LogiX-VN · Phân loại ảnh kiện hàng cho 100 trạm phân loại

> Ứng dụng dùng lại đúng model ResNet-18 của Section 1. Số máy kiểm nằm trong [`design.yaml`](design.yaml);
> manifest trong [`manifests/`](manifests/). Mỗi con số ghi rõ loại: **đo** (S1/S2/S3 trên máy tôi), **giả định** (có lý
> do), hoặc **tính** (công thức). Phép đo riêng cho S3: [`measure_s3.py`](measure_s3.py) → [`measurements_s3.txt`](measurements_s3.txt).

## 1. Ứng dụng và tải

**Ai dùng:** camera đặt trên mỗi băng chuyền ở trạm phân loại. Mỗi kiện đi qua → camera chụp 1 ảnh → dịch vụ trả về loại
kiện → bộ gạt (diverter) đẩy kiện sang làn tương ứng. Hiện tại: 1 trạm thử nghiệm. Mục tiêu: **100 trạm** (100×).

**Đường đi của một request:**
camera → `gateway` (nhận ảnh, kiểm tra, thu nhỏ về uint8 32×32 = 3 KB) → hàng đợi Redis → `gpu-inference` (gom batch động
≤ 64 ảnh / cửa sổ 20 ms, resize 64×64 + normalize trên GPU, ResNet-18 fp16 channels_last) → kết quả về gateway → bộ gạt.

| Đại lượng | Giá trị | Loại | Vì sao tin |
|---|---:|---|---|
| λ peak | **300 req/s** | giả định | 100 trạm × ~3 kiện/s/băng chuyền lúc cao điểm đầu ca sáng/chiều |
| Peak / trung bình | **3×** | giả định | ngoài 2 đỉnh đầu ca, mỗi trạm ~1 kiện/s → λ trung bình ≈ 100 req/s |
| SLO p95 | **200 ms** | giả định | băng chuyền ~1 m/s, camera đặt trước bộ gạt ~0.3 m → cần kết quả trong ~200–300 ms |

**Nếu giả định sai:**
- Cao điểm 5× (mùa sale) → λ = 500 req/s: tầng GPU vẫn chỉ cần ⌈500 / 4427⌉ = 1 GPU tính toán; gateway lên ⌈500/175⌉ = 3.
- Gấp 10× giả định (3000 req/s): GPU ⌈3000/4427⌉ = 1 → vẫn 2 GPU (N+1). Hệ thống chỉ cần GPU thứ 3 khi λ > 8855 req/s.
  Thứ vỡ trước khi tải tăng là **gateway** (CPU, Python) chứ không phải GPU.
- SLO chặt hơn (50 ms): vẫn đạt — batch 64 có p95 7.3 ms (S1 `infer-batch-64`), cửa sổ gom batch giảm xuống 10 ms.

## 2. Nút thắt nằm ở đâu, và tôi biết bằng cách nào

| Bước | Loại | Bằng chứng |
|---|---|---|
| Tiền xử lý ảnh (resize, normalize) | **CPU-bound** nếu làm bằng PIL trên CPU | **S1 đo:** baseline chờ dữ liệu 8.5 ms/bước; chuyển sang GPU → 0.5 ms/bước, infer 949 → 2150 img/s (2.27×) |
| Inference ResNet-18 | **GPU, nhưng bị giới hạn bởi chi phí gọi kernel ở batch nhỏ** | **S3 đo:** thời gian 1 batch gần như cố định ~6.3–9 ms từ batch 1 đến 64 → batch 1: 110 img/s, batch 64: 10 154 img/s. **S1:** X = **8855 img/s** ở batch 256 fp16, p95 12.7 ms |
| Gateway chờ kết quả | **IO-bound** | **S2 đo:** W3 (chờ 60 ms) đạt 7.9× với threads/async, chỉ 4.8× với processes (trả ~0.5 s spawn) → gateway viết async |
| Logic Python thuần (nếu có) | CPU-bound giữ GIL | **S2 đo:** W1 processes chỉ 2.2× ở 8 process, Amdahl s ≈ 0.33 → không đặt xử lý Python nặng trên đường đi của request |

**Kết luận:** với λ = 300 req/s, GPU dư sức (1 T4 xử lý ~8855 img/s); điều quyết định là **gom batch** — không gom thì mỗi ảnh
tốn 9 ms và 1 GPU chỉ phục vụ 110 req/s. Nút thắt khi tải tăng tiếp là gateway (CPU) và hàng đợi, không phải GPU.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, Little `L = λ·W`, headroom cold start `λ·T_cold`.

| Tầng | λ | X / replica | ρ | replicas peak | min | W | L = λW | T_cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gateway (Deployment) | 300 | 250 req/s *(giả định: 1 tiến trình async)* | 0.7 | ⌈300/175⌉ = **2** | 2 | 0.05 s | **15** | 5 s |
| queue (Redis managed) | 300 | 20 000 | 0.5 | **1** | 1 | 0.002 s | 0.6 | — |
| gpu-inference (Deployment, 1 T4) | 300 | **8855 img/s** *(S1)* | 0.5 | ⌈300/4427⌉ = **1** | **2** | 0.03 s | **9** | **40 s** |

- **X của tầng GPU:** lấy thẳng X_gpu = 8855 img/s từ `results/s1.json` (tag `channels-last`), với giả định T4 xấp xỉ RTX 3050
  Laptop (cùng có tensor core fp16; T4 mạnh hơn về lý thuyết nhưng bị giới hạn 70 W). ρ = 0.5 để chừa chỗ cho đột biến.
- **Vì sao min = 2 lớn hơn peak tính được = 1:** tính toán chỉ cần 1 GPU, nhưng 1 GPU là điểm hỏng duy nhất của cả 100 trạm.
  Chạy 2 replica ở 2 zone (N+1): mất 1 replica, cái còn lại chạy ở 300/8855 ≈ 3.4% tải — vẫn dư.
- **W của tầng GPU:** ≤ 20 ms chờ gom batch + ~7 ms batch 64 (p95 S1 `infer-batch-64` = 7.3 ms) + copy → 0.03 s.
  Tổng cộng qua gateway ≈ 50 ms, còn ~150 ms trong SLO 200 ms cho mạng camera ↔ cluster.
- **T_cold:** S1 đo được 0.47 s, nhưng đó chỉ là phần build model + batch đầu (torch đã import, CUDA đã khởi tạo trong lúc
  train). Đo riêng một tiến trình mới (S3): import torch 2.42 s + CUDA context 0.13 s + load/prepare/batch đầu 2.98 s = **5.5 s**.
  Cộng kéo image ~3 GB (giả định ~35 s khi node chưa cache) → **~40 s**.
- **Headroom cold start:** trong 40 s một pod GPU mới khởi động có `λ·T_cold` = 300 × 40 = **12 000 request** đến. Không thể
  chờ autoscaler phản ứng rồi mới có công suất → luôn giữ 2 replica nóng; pre-scale theo lịch trước 2 đỉnh đầu ca; image đặt
  sẵn trên node (pre-pull DaemonSet) để T_cold về ~5.5 s.

## 4. Kiến trúc

```
 100 trạm × camera
        │  HTTP (1 ảnh / kiện)
        ▼
 ┌────────────────┐  push uint8 32×32  ┌──────────────┐  pop batch ≤ 64    ┌───────────────────────┐
 │ gateway        │ ─────────────────▶ │ Redis queue  │ ─────────────────▶ │ gpu-inference          │
 │ Deployment     │                    │ (managed)    │  (cửa sổ 20 ms)     │ Deployment, 1 T4 / pod │
 │ async, CPU     │ ◀───────────────── │ parcels-in   │ ◀──── kết quả ──── │ fp16 + channels_last   │
 │ HPA: in-flight │   class + conf     └──────────────┘                    │ KEDA: độ dài hàng đợi  │
 └────────────────┘                                                        └───────────────────────┘
        │ conf < 0.6 → làn thủ công                                                    ▲
        ▼                                                                              │ Kueue: tối đa 12 × T4
   bộ gạt (diverter)                                                 cohort "logix" (training mượn GPU lúc rảnh)
```

- **gateway** — Deployment, scale theo số request đang xử lý (`http_requests_in_flight`), vì phần lớn thời gian nó chỉ chờ.
- **gpu-inference** — Deployment, **không** dùng serverless/scale-to-zero: cold start 5.5–40 s phá SLO 200 ms.
  Scale bằng KEDA theo **độ dài hàng đợi** Redis.
- **Vì sao không scale theo CPU — số đo của tôi ở S2** (cùng trace, seed 1781, T_cold từ S1):

  | Policy | p95 chờ | Vượt SLO 2 s | worker-giây | Cost (sim) | Số lần scale |
  |---|---:|---:|---:|---:|---:|
  | CPU (kiểu HPA, target 60%) | **118 s** | 90.7% task | 201 | 17 770 | **0** |
  | Theo hàng đợi | **1.0 s** | 0% | 335 | 335 | 6 |

  Worker IO-/GPU-bound bận 100% vẫn chỉ ~15% CPU, nên HPA theo CPU **không scale lần nào** trong khi hàng đợi lên 982 task.
- **Vì sao có hàng đợi:** tách tốc độ đến (giật theo băng chuyền) khỏi tốc độ GPU; là chỗ gom batch động (thứ làm GPU nhanh
  gấp ~90 lần batch 1); là tín hiệu scale chính xác nhất.

## 5. GPU

- **Loại:** NVIDIA **T4 16 GB** (AWS g4dn.xlarge, $0.526/giờ on-demand). Có tensor core fp16 — thứ S1 đo thấy giúp infer
  7.8× khi batch đủ lớn. ResNet-18 fp16 dùng < 1 GB VRAM; T4 thừa bộ nhớ nhưng là GPU có tensor core rẻ nhất.
- **Số lượng:** 2 (N+1) thường trực; KEDA cho lên tối đa 12 khi tải vượt giả định.
- **Chia sẻ:** **dedicated, 1 GPU nguyên / pod.** Không time-slicing: các pod chen nhau trên một GPU làm p95 dao động.
  Không MIG: T4 không hỗ trợ MIG (chỉ A100/H100…). Vì một pod chỉ dùng ~3% công suất GPU, **MPS** là cải tiến hợp lý tiếp
  theo nếu muốn đặt thêm model khác (ví dụ OCR nhãn kiện) lên cùng T4 — nhưng chưa cần ở tải hiện tại.
- **Nhiều team:** team phân loại (inference) và team ML (training lại model hằng tuần) dùng chung cluster. Kueue
  `ClusterQueue logix-gpu` quota 12 T4 trong cohort `logix`: training được mượn GPU rảnh ban đêm, inference ưu tiên đầu ca.

## 6. Manifest

| File | Nội dung |
|---|---|
| [`inference-gpu.yaml`](manifests/inference-gpu.yaml) | Deployment GPU (`nvidia.com/gpu: 1`), `--max-batch=64 --max-wait-ms=20`, startupProbe đủ dài cho cold start, **readinessProbe `/ready` chỉ trả 200 khi weights đã lên GPU và chạy xong 1 batch warm-up**, livenessProbe riêng, rolling `maxUnavailable: 0`, Service, PodDisruptionBudget |
| [`autoscale-queue.yaml`](manifests/autoscale-queue.yaml) | KEDA ScaledObject theo độ dài list Redis, min 2 / max 12, poll 5 s (đúng nhịp policy S2), scale-down chờ 120 s > 1 cold start |
| [`gateway-and-quota.yaml`](manifests/gateway-and-quota.yaml) | gateway Deployment + HPA theo in-flight; Kueue ResourceFlavor / ClusterQueue / LocalQueue cho quota 12 T4 |

## 7. Khi nó hỏng

| Tình huống (riêng của ứng dụng này) | Phát hiện | Phản ứng |
|---|---|---|
| Ống kính camera một trạm bẩn / đổi ánh sáng: ảnh vẫn hợp lệ nhưng mờ, model **tự tin phân loại sai** | confidence trung bình và phân bố lớp **theo từng trạm** lệch so với baseline 7 ngày của chính trạm đó; tỉ lệ kiện vào thùng reject | kiện có confidence < 0.6 của trạm đó đi làn thủ công; báo vận hành vệ sinh camera — các trạm khác không bị ảnh hưởng |
| Đầu ca: hàng đợi tăng nhanh hơn tốc độ pod GPU mới khởi động (40 s × 300 req/s = 12 000 request) | độ dài hàng đợi, tuổi message cũ nhất > 150 ms; số pod Running nhưng chưa Ready | luôn giữ 2 replica nóng; pre-scale theo lịch 10 phút trước mỗi đỉnh; pre-pull image; gateway chuyển sang chế độ "giữ kiện trên băng chuyền" thay vì timeout |
| Phát hành model mới bị lệch tiền xử lý (resize khác lúc train) → độ chính xác giảm âm thầm, không có lỗi nào | shadow traffic: tỉ lệ khớp dự đoán model mới vs model đang chạy < **98%** (đúng ngưỡng guard của S1 bench) | canary 5% + tự rollback; mỗi lần chỉ thay 1 pod (`maxUnavailable: 0`) |

## 8. Chi phí và một phương án rẻ hơn

| | Giá trị | Cách tính |
|---|---:|---|
| GPU-giờ/ngày, tối thiểu | **48** | 2 T4 × 24 h |
| GPU-giờ/ngày, peak | **48** | peak vẫn chỉ cần 1 GPU tính toán; GPU thứ 2 là dự phòng |
| Chi phí GPU/ngày | **$25.25** | 48 × $0.526 |
| Request/ngày | 8.64 M | λ trung bình 100 req/s × 86 400 s |
| **$ / 1000 request** | **$0.0029** | 25.25 / 8 640 |

**Phương án rẻ hơn A — chạy inference trên CPU (đã đo).** ResNet-18 fp32 trên 8 luồng CPU laptop: **357 img/s ở batch 16
(44.8 ms/batch), 481 img/s ở batch 64** ([measurements_s3.txt](measurements_s3.txt)). Lấy ~400 img/s cho một node 8 vCPU
(c6i.2xlarge ≈ $0.34/h), ρ = 0.6 → ⌈300/240⌉ = 2 node ở peak, 1–2 node ngoài giờ.

| | GPU (2 × T4) | CPU (c6i.2xlarge) |
|---|---|---|
| Chi phí/giờ ở peak 300 req/s | $1.05 | 2 × $0.34 = **$0.68** |
| Latency một batch | ~7 ms | ~45 ms (vẫn trong SLO 200 ms) |
| Tăng tải | gần như miễn phí đến ~8855 req/s | +1 node mỗi ~240 req/s |

**Điểm hòa vốn:** GPU cố định $1.052/h; CPU tốn $0.34/h cho mỗi 240 req/s → CPU rẻ hơn khi cần ≤ 3 node, tức
**λ peak ≤ ~720 req/s**. Ở 300 req/s, CPU tiết kiệm ~35% (~$9/ngày). **Cái giá:** latency tăng ~6 lần (ít đệm SLO hơn khi
mạng chậm), và chỉ cần tải gấp ~2.4 lần giả định là GPU rẻ hơn — đúng loại tăng trưởng mà bài toán 100× hướng tới.
Tôi giữ GPU vì tải đang tăng, nhưng ghi lại CPU là phương án đúng nếu LogiX-VN dừng ở ~100 trạm.

**Phương án rẻ hơn B — T4 spot (~65% rẻ hơn):** giữ 1 replica on-demand + 1 spot. Cái giá: spot bị thu hồi với 2 phút báo
trước — chấp nhận được vì replica on-demand còn lại tự gánh toàn bộ tải (3.4% công suất).
