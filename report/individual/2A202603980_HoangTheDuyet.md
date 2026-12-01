# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Hoàng Thế Duyệt
- MSSV: 2A202603980
- Lớp: K5 · L3 · Track 2 · phòng H202
- Link repo bài nộp: https://github.com/theduythg/K5-L3L4-Track2-DAY17-HoangTheDuyet-2A202603980-GPU-Platform
- Ngày học Day17 theo lịch lớp: 01/12/2026
- Môi trường S1 và laptop S2: **cùng một laptop** Windows 11, CPU 8 luồng (AMD64), GPU NVIDIA GeForce RTX 3050 6GB Laptop
  (sm_86, driver 591.66), Python 3.11.9, PyTorch 2.11.0+cu128 trong venv của repo.
- Nguồn S1: **số đo GPU thật của tôi** (GPU local), không dùng fixture. `results/s1.json` có `valid: true`.

## 2. Tóm tắt cách làm

1. **CP1:** khai báo MSSV, kiểm tra laptop (`check local`: Python, spawn, IO đạt; gợi ý 8 worker), tự cài PyTorch CUDA vào
   venv, chạy verification ladder và `check env`.
2. **S1:** đo baseline + profile trước khi sửa, thấy nút thắt nằm ở CPU (PIL tiền xử lý, chi phí gửi kernel ở batch 16) chứ
   không phải GPU. Sửa từng thứ một qua 8 tag; 2 tag không giúp (workers-4, amp-fp16 ở batch 16) được giữ kết quả và hoàn tác.
   Infer tăng 9.33×, train 1.79×, agreement ≥ 0.993 ở mọi tag.
3. **S2:** lưu dự đoán trước, đo matrix 12/12, sửa spawn/pickle/async, đo scaling W1 và fit Amdahl, sửa 2 lỗi shard, viết
   policy theo hàng đợi và so với policy CPU.
4. **S3:** thiết kế dịch vụ phân loại kiện LogiX-VN cho 100 trạm dùng chính model S1, đo thêm cold start đầy đủ và throughput
   CPU/GPU ở batch nhỏ để sizing và so phương án rẻ hơn.

Checkpoint: CP1–CP5 đều có sản phẩm. Giới hạn bằng chứng: S1 đo trên GPU laptop (không phải T4 của thiết kế S3); số train
dao động ±15% giữa các lần chạy do nhiệt độ GPU laptop; matrix S2 đo lúc máy đang tải PyTorch ở nền.

## 3. Kết quả và bằng chứng

### S1 — GPU

- [STACK.md](../../submission/s1/STACK.md) · [verification_ladder.txt](../../submission/s1/verification_ladder.txt) ·
  [OPTIMISE.md](../../submission/s1/OPTIMISE.md) · [s1.json](../../results/s1.json) · [env.json](../../results/env.json)
- Baseline: `results/s1/bench_baseline.json` + `results/s1/profile_baseline_summary.json` (commit `c46b273`).
- Tag tối ưu: `gpu-prep`, `no-item-sync`, `infer-batch-256`, `amp-infer`, `channels-last`, `infer-batch-64`; không giúp:
  `workers-4`, `amp-fp16` — mỗi tag là `results/s1/bench_<tag>.json` + một commit `S1: <tag>`. Profile sau sửa:
  `results/s1/profile_gpu-prep_summary.json`.
- Export: **`channels-last`** → X_gpu **8855 img/s** (batch 256), p95 **12.7 ms**, T_cold **0.47 s**.
- Thay đổi không giúp: `amp-fp16` ở batch 16 làm train chậm 23% và infer chậm 22% vì nút thắt là số kernel CPU phải gửi,
  autocast lại thêm kernel ép kiểu; cùng thay đổi đó ở batch 256 (`amp-infer`) lại tăng infer 28% (chi tiết trong OPTIMISE).

### S2 — Cụm worker

- [Dự đoán ban đầu](../../submission/s2/predictions.yaml) — commit **`40c7116` "S2: predictions"**, trước commit matrix `9ccea85`.
- [FINDINGS.md](../../submission/s2/FINDINGS.md) · [s2.json](../../results/s2.json)
- Spawn: `python run.py s2 spawn` chạy sạch (guard `__main__` trong `lab/s2/demo_spawn.py`).
- Matrix 12/12 (`results/s2/matrix.json`): W1 processes 1.62×, W2 threads 7.61×, W3 threads/async 7.9×.
- Scaling W1 (`results/s2/scale_w1_processes.json`): S(8) = 2.23, Amdahl **s ≈ 0.33** — phần tuần tự là chi phí khởi động pool.
- Shard (`results/s2/shard.json`): 6000/6000 đúng một lần, imbalance **1.02×** (bản gốc: mất tới 4549 hoặc trùng 2113 kiện).
- Policy: CPU p95 chờ **118 s**, cost 17 770 (không scale lần nào) vs hàng đợi p95 **1.0 s**, cost **335**
  (`results/s2/autoscale_cpu_sim.json`, `autoscale_queue_sim.json`); trên seed công khai ×0.54–0.82 policy tham chiếu.

### S3 — Thiết kế scale

- [design.yaml](../../submission/s3/design.yaml) · [DESIGN.md](../../submission/s3/DESIGN.md) — 8 câu hỏi theo đúng 8 mục.
- Manifest: [inference-gpu.yaml](../../submission/s3/manifests/inference-gpu.yaml) ·
  [autoscale-queue.yaml](../../submission/s3/manifests/autoscale-queue.yaml) ·
  [gateway-and-quota.yaml](../../submission/s3/manifests/gateway-and-quota.yaml)
- Đo thêm cho S3: [measure_s3.py](../../submission/s3/measure_s3.py) → [measurements_s3.txt](../../submission/s3/measurements_s3.txt).
- Ứng dụng: phân loại ảnh kiện LogiX-VN, λ peak 300 req/s, peak/avg 3×, SLO p95 200 ms, T4. `python run.py s3 check`: 22/22.
- Bonus: (1) tự cài PyTorch CUDA trên GPU local kèm verification ladder (STACK.md + verification_ladder.txt) — driver có sẵn, tôi cài PyTorch + CUDA runtime/cuDNN qua wheel; (2) **gloo all-reduce vs công thức ring**: [ALLREDUCE.md](../../submission/bonus/ALLREDUCE.md), lệnh `python submission/bonus/gloo_allreduce.py` → `results/bonus/gloo_allreduce.json`; (3) **Ray local cho bậc 5**: [RAY.md](../../submission/bonus/RAY.md), `python submission/bonus/ray_stage5.py` → `results/bonus/ray_stage5.json`.

## 4. Quyết định kỹ thuật

- **Tiền xử lý nằm trong `forward` của model** (subclass ResNet-18, buffer mean/std không lưu): một thay đổi duy nhất mà
  train, infer và profiler đều dùng được, và checkpoint vẫn nạp được vào bản tham chiếu fp32 (commit `945d1f4`).
- **Không dùng AMP cho train**: đo ở batch 16 thấy chậm hơn (`88bc26c`); chỉ bật fp16 cho infer khi batch đủ lớn (`3b8ab62`).
- **Export `channels-last` nhưng phục vụ thật bằng batch động ≤ 64**: batch 64 chỉ kém 1.3% throughput mà p95 thấp hơn 43%.
- **Policy theo hàng đợi** với thời gian xả backlog 2 s: thử 2/5/10 s trên seed công khai, 2 s rẻ nhất.
- **Con số tôi bảo vệ:** X_gpu = **8855 img/s** — từ `results/s1/bench_channels-last.json` lượt infer thứ 2: 2000 ảnh chia cho
  tổng thời gian end-to-end (gồm lấy batch từ loader, copy lên GPU, model). Đơn vị ảnh/giây trên một GPU RTX 3050 Laptop.
  Giảm batch về 16 thì còn ~2000 img/s (chi phí gửi kernel chiếm hết); tắt fp16 về 5793; ở S3, nếu tải 300 req/s đến từng
  ảnh một mà không gom batch thì một GPU chỉ phục vụ ~110 img/s (đo batch 1: 9 ms).

## 5. Khó khăn và cách xử lý

- **Tải PyTorch đứt giữa chừng** (pip dừng ở 2.2/2.75 GB và xóa file tạm): chuyển sang `curl -C -` để tải tiếp có thử lại,
  kiểm tra sha256 rồi cài từ file. Kiểm tra lại: `torch.cuda.is_available() = True`.
- **`s1 profile` sẽ lỗi nếu Dataset trả uint8 mà model không xử lý**: đặt tiền xử lý trong `forward` thay vì trong vòng train;
  profile sau sửa chạy được (`profile_gpu-prep_summary.json`).
- **Matrix ban đầu lỗi ở processes/async và `demo_spawn` lỗi bootstrapping**: guard `__main__`, bỏ lambda (không pickle được),
  viết `run_async` với Semaphore; matrix sau đó 12/12.
- **Train dao động ±15% giữa các lần chạy dù code giống nhau** (GPU laptop): chỉ kết luận khi chênh lệch lớn hơn mức đó.

## 6. Tự đánh giá

- `python run.py grade`: phần script ước tính **67/67** (S1 25/25, S2 30/30, S3 12/12). Ngưỡng speed-up GPU chưa được hiệu
  chuẩn (cảnh báo của grader), nên điểm S1 chỉ là tham khảo. 33 điểm TA và vấn đáp chưa chấm.
- `python run.py status`: đủ các mục. `python run.py s3 check`: 22/22.
- **Công cụ AI đã dùng:** Claude Code (Anthropic) trong terminal. Mục đích và phạm vi:
  - giải thích khái niệm (GIL, spawn, AMP, Little, Amdahl…), đọc lỗi;
  - cài môi trường, **viết code** các thay đổi trong `lab/s1/pipeline.py`, `lab/s2/*.py`, chạy các lệnh đo và commit theo tag;
  - **soạn thảo** `STACK.md`, `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.md`, `design.yaml`, các manifest và báo cáo này từ số đo do
    lệnh `run.py` sinh ra trên máy tôi;
  - 9 dự đoán S2 và các giả định S3 (ứng dụng, 300 req/s, 3×, 200 ms, T4) do tôi chọn trước khi đo.
  - Không có số đo nào được sửa tay: mọi JSON trong `results/` do lệnh của lab sinh ra.

## 7. Tài liệu tham khảo

- Tài liệu trong repo lab: `docs/`, `RULES.md`, `RUBRIC.md`.
- PyTorch docs: Automatic Mixed Precision (`torch.autocast`, `GradScaler`), channels_last memory format, CUDA semantics
  (asynchronous execution, `non_blocking`), `torch.cuda.get_arch_list`.
- NVIDIA: CUDA compatibility (driver ↔ runtime), compute capability / PTX JIT.
- KEDA Redis list scaler; Kubernetes probes (startup/readiness/liveness); Kueue ClusterQueue/LocalQueue.
- Giá AWS EC2 on-demand us-east-1 (g4dn.xlarge, c6i.2xlarge) — giá tham khảo, cần kiểm tra lại tại thời điểm dùng.
