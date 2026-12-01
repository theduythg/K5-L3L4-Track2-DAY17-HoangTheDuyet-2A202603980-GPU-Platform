# S2 · FINDINGS — một cụm trên laptop

Máy đo: Windows 11, Python 3.11.9, 8 CPU logic, start method `spawn` (bắt buộc trong lab). `n_workers = 8` theo gợi ý
của `python run.py check local`. Dự đoán ở `submission/s2/predictions.yaml`, commit `40c7116` **trước** khi chạy matrix
(commit kết quả: `9ccea85`).

## 1. Dự đoán vs đo (speed-up so với tuần tự, `results/s2/matrix.json`)

| Việc | Cách | Thời gian | Đo | Dự đoán | Đúng/sai |
|---|---|---:|---:|---:|---|
| W1 Python thuần | threads | 2.911 s | **0.67×** | 1.0× | sai (chậm hơn cả tuần tự) |
| W1 | processes | 1.203 s | **1.62×** | 4.5× | sai nhiều |
| W1 | async | 3.038 s | 0.64× | 1.0× | sai nhẹ |
| W2 sha256 (C) | threads | 0.278 s | **7.61×** | 5.0× | sai (tốt hơn dự đoán) |
| W2 | processes | 0.789 s | **2.68×** | 5.0× | sai |
| W2 | async | 2.151 s | 0.98× | 1.0× | đúng |
| W3 IO 60 ms | threads | 0.841 s | 7.88× | 8.0× | đúng |
| W3 | processes | 1.389 s | **4.77×** | 7.0× | sai |
| W3 | async | 0.840 s | 7.89× | 8.0× | đúng |

Tuần tự: W1 1.947 s (16 task ≈ 0.12 s/task), W2 2.118 s (16 task), W3 6.624 s (96 task × ~69 ms).

### Giải thích các ô đoán sai

**Một chi phí cố định giải thích cả ba ô processes.** Với `spawn`, `ProcessPoolExecutor` phải khởi động 8 interpreter
Python mới, mỗi con import lại `lab.s2.workloads`, rồi gửi task/kết quả qua pickle. Lấy thời gian processes trừ đi thời
gian lý tưởng (tuần tự / 8):

| Việc | processes đo | tuần tự / 8 | Chênh = chi phí pool |
|---|---:|---:|---:|
| W1 | 1.203 s | 0.243 s | ~0.96 s |
| W2 | 0.789 s | 0.265 s | ~0.52 s |
| W3 | 1.389 s | 0.828 s | ~0.56 s |

Chi phí khởi động pool khoảng **0.5–1 s** trên Windows, trong khi cả bài W1/W2 chỉ ~2 s. Tôi dự đoán processes 4.5–7× vì
nghĩ đến số lõi mà quên rằng việc quá nhỏ so với giá khởi động. Processes chỉ đáng khi mỗi worker làm đủ lâu để khấu hao spawn.

**W1 threads 0.67× (chậm hơn tuần tự).** Tôi đoán 1× vì GIL chỉ cho một thread chạy bytecode. Thực tế còn tệ hơn:
8 thread liên tục giành GIL (CPython buộc nhả GIL mỗi 5 ms để thread khác chạy), mỗi lần chuyển tốn chi phí khóa và
làm nguội cache, nên tổng thời gian tăng ~50%.

**W1 async 0.64×.** `_cpu_in_loop` (`lab/s2/measure.py`) gọi hàm CPU bên trong coroutine: không có `await` nào nên event
loop không thể chuyển việc, các task chạy lần lượt như tuần tự cộng thêm chi phí tạo coroutine/`gather`. Phần chậm hơn
1× còn lại nằm trong nhiễu đo (lần đo này máy đang tải PyTorch ở nền). Kết luận giữ nguyên: async không giúp việc CPU.

**W2 threads 7.61× (tốt hơn dự đoán 5×).** `hashlib.sha256.update` trên khối 1 MB **nhả GIL** khi vào code C, nên 8 thread
băm song song thật. Threads không phải spawn hay pickle gì, nên đạt gần tuyến tính: 0.278 s ≈ 2.118/8 = 0.265 s.
Con số này cũng cho thấy máy có đủ 8 luồng phần cứng chạy song song cho code C — tôi đã đoán sai rằng chỉ có ~4–5 lõi hiệu dụng.

**W3 processes 4.77× < threads 7.88×.** Cả hai đều chỉ chờ socket; 8 worker chờ song song nên lý tưởng là 8×. Threads
đạt đúng mức đó. Processes trả thêm ~0.56 s khởi động pool trên tổng 0.83 s → chỉ 4.8×. Async đạt 7.89× vì semaphore cho
8 request bay cùng lúc, giống 8 thread nhưng chỉ dùng 1 thread.

**Quy tắc rút ra:** Python thuần → processes (và việc phải đủ lớn); thư viện C nhả GIL → threads là đủ, rẻ hơn;
chờ IO → threads hoặc async, không cần processes.

## 2. Amdahl cho W1 với processes (`results/s2/scale_w1_processes.json`)

| n | Thời gian | S(n) | Hiệu suất S/n | s suy ra `(n/S − 1)/(n − 1)` |
|---:|---:|---:|---:|---:|
| 1 | 2.243 s | 1.00 | 100% | — |
| 2 | 1.595 s | 1.41 | 70% | 0.42 |
| 4 | 0.960 s | 2.34 | 58% | 0.24 |
| 8 | 1.007 s | 2.23 | 28% | 0.37 |

Fit bình phương nhỏ nhất `S(n) = 1/(s + (1−s)/n)` trên 4 điểm: **s ≈ 0.33**, tức trần speed-up **1/s ≈ 3×** dù có bao
nhiêu process.

**s nói gì?** Code W1 là 16 vòng lặp độc lập, bản thân gần như không có phần tuần tự. "Phần không song song được" ở đây là
**chi phí cố định của pool**: tạo process bằng spawn, import lại module, pickle, gom kết quả. Kiểm tra: với n = 8,
1.007 s ≈ chi phí cố định + 2.243/8 (0.28 s) → chi phí cố định ≈ 0.73 s ≈ 0.33 × 2.243 s — khớp với s.

Hệ quả:
- n = 8 không nhanh hơn n = 4: phần song song đã nhỏ (0.28 s) so với chi phí cố định, và mỗi process thêm lại tốn thêm
  thời gian khởi động.
- s không phải hằng số của thuật toán mà phụ thuộc kích thước việc: nếu mỗi task dài gấp 10 lần, chi phí 0.7 s chỉ còn
  ~3% tổng → s giảm mạnh và đường cong gần tuyến tính hơn. Với hệ thống thật: giữ worker sống lâu (pool dùng lại),
  đừng spawn theo từng request.

## 3. Shard (`results/s2/shard.json`)

| Phiên bản | Đúng 1 lần | Trùng | Mất | Imbalance |
|---|---:|---:|---:|---:|
| Gốc, lần chạy 1 | 897 | 554 | 4549 | 0.78× |
| Gốc, lần chạy 2 | 3887 | 2113 | 0 | 3.20× |
| Đã sửa | 6000 | 0 | 0 | **1.02×** |

Hai lỗi:
1. `hash(str)` của Python được **salt ngẫu nhiên theo từng process** (`PYTHONHASHSEED`). Mỗi worker spawn tính
   `hash("HCM") % 4` ra số khác nhau → có kiện được nhiều worker nhận, có kiện không ai nhận; hai lần chạy cho hai kết quả
   khác hẳn. Lỗi này không thấy được nếu test trong một process. Sửa: `zlib.crc32`, cho cùng giá trị ở mọi process.
2. Khóa là **mã kho**: HCM chiếm 9/20 ≈ 45% số kiện, nên kể cả khi hash ổn định, worker nhận HCM gánh ≈ 0.45 × 4 = 1.8×
   mức trung bình (> 1.25). Sửa: khóa là toàn bộ `parcel_id` → 1.02×.

Đánh đổi: chia theo kho giữ các kiện cùng kho ở một worker (tiện gom tuyến, cache theo kho); chia theo id thì đều tải nhưng
mất tính cục bộ đó.

## 4. Policy CPU (HPA) vs policy theo hàng đợi

Cùng điều kiện: trace seed 1781 (sinh từ MSSV), T_cold = 0.47 s lấy từ `results/s1.json`, capacity 8 task/s/worker,
quyết định mỗi 5 s, cost = worker-giây + 0.2 × giây chờ vượt SLO 2 s (`lab/s2/sim.py`).

| Policy | p95 chờ | Task vượt SLO | worker-giây | Giây chờ vượt SLO | **Cost** | Số lần scale | Worker tối đa | Hàng đợi tối đa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · CPU (kiểu HPA) | **118 s** | 90.7% | 201 | 87 847 | **17 770** | **0** | 1 | **982** |
| B · theo hàng đợi | **1.0 s** | 0% | 335 | 0 | **335** | 6 | 7 | 33 |

(`results/s2/autoscale_cpu_sim.json`, `results/s2/autoscale_queue_sim.json`)

**Vì sao A không phản ứng:** worker ở đây là IO-bound — bận 100% vẫn chỉ dùng ~15% CPU (`CPU_PER_BUSY = 0.15`). CPU
đo được cao nhất 15%, thấp hơn target 60%, nên công thức HPA `ceil(current × cpu/target)` luôn ra ≤ 1 worker: **không
scale lần nào** suốt 90 s, trong khi hàng đợi lên tới 982 task và p95 chờ 118 s. A "rẻ" về worker-giây (201) chỉ vì nó
không làm việc — phần phạt chờ (87 847 giây vượt SLO × 0.2) làm tổng cost gấp **53 lần** B.

**Policy B (`lab/s2/policy.py`)** scale theo việc đang chờ:
- nhu cầu (task/s) = `running` (đang phục vụ) + `waiting / 2 s` (xả backlog trong khoảng SLO);
- số worker = ⌈nhu cầu / (capacity × 0.9)⌉, trả về **tổng** mong muốn — worker đang khởi động đã nằm trong `ready + starting`
  nên không bị đếm hai lần;
- chỉ scale-down khi mọi khuyến nghị trong cửa sổ `max(T_cold, 10 s)` gần nhất đều thấp hơn, để không phải trả cold start lần nữa.

B tốn thêm 134 worker-giây (+67%) để đổi lấy p95 chờ từ 118 s xuống 1 s. Trên 6 cấu hình công khai của grader
(seed 11/12/13, T_cold 10 s và 40 s), cost của B bằng **×0.54 – ×0.82** policy tham chiếu (`python run.py grade`).

**Đánh đổi của tham số:**
- `drain_s` (thời gian xả backlog): nhỏ → scale mạnh tay khi có burst, tốn worker-giây; lớn → rẻ hơn nhưng chờ lâu hơn.
  Tôi thử 2 / 5 / 10 s trên seed công khai: 2 s cho cost thấp nhất (×0.54–0.82), 5 s ×0.53–0.92, 10 s lên ×0.65–1.18 vì để
  hàng đợi tồn lâu và bị phạt chờ.
- cửa sổ giữ trước khi scale-down: T_cold càng lớn càng phải giữ lâu; với T_cold 40 s, giảm worker vội rồi burst quay lại
  là mất 40 s không có công suất.
- Ở lần chạy của tôi T_cold chỉ 0.47 s nên B scale lên/xuống 6 lần mà gần như không tốn gì; với T_cold 40 s (như pod GPU
  thật ở S3) cùng policy sẽ phải giữ worker lâu hơn — đó là lý do S3 giữ `replicas_min = 2` và pre-scale theo lịch.
