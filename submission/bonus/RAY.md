# Bonus · Bậc 5 viết lại bằng Ray local

**Lệnh:** `python -m pip install "ray==2.*"` (chỉ cho bonus, không nằm trong `requirements.txt`), rồi
`python submission/bonus/ray_stage5.py` → [`results/bonus/ray_stage5.json`](../../results/bonus/ray_stage5.json).
Ray 2.60.1, Python 3.11.9, cùng laptop 8 CPU logic. Cùng workload của lab (`w1_route_cost`, `w2_checksum`) và cùng
`shard_key`/`shard_of` đã sửa.

Phép đo multiprocessing chạy trong một interpreter **riêng không import ray**: với `spawn`, mỗi process con import lại
`__main__`; lần đầu tôi đo chung một file nên mỗi con của ProcessPool cũng import ray, làm ProcessPool chậm oan
(2.93 s thay vì 0.88 s). Bản cuối đã tách ra.

## Số đo

**W1 — 16 task Python thuần, 8 worker**

| Cách | Thời gian | Speed-up |
|---|---:|---:|
| Tuần tự | 1.72 s | 1.00× |
| `ProcessPoolExecutor(8)` (runner của lab, tạo pool mới) | 0.88 s | 1.96× |
| `ray.init` (khởi động raylet, GCS, object store) | 5.57 s | — |
| Ray, lần gọi đầu (worker process đang khởi động) | 4.21 s | 0.41× |
| Ray, lần gọi sau (worker đã chạy sẵn) | **0.45 s** | **3.81×** |

**Bậc 5 — chia 6000 kiện cho 4 worker**

| Cách | Wall | Đúng 1 lần | Trùng | Mất | Imbalance |
|---|---:|---:|---:|---:|---:|
| `multiprocessing` (`lab/s2/distdata.run`) | 1.67 s | 6000 | 0 | 0 | 1.02× |
| Ray tasks (sau khi cluster đã chạy) | **1.05 s** | 6000 | 0 | 0 | 1.02× |

## Đọc kết quả

- **Ray không làm phần tính nhanh hơn — nó trả trước chi phí khởi động và giữ worker sống.** `ray.init` + lần gọi đầu
  tốn ~9.8 s, gấp ~11 lần chi phí một ProcessPool. Nhưng khi worker đã sống, 16 task W1 chỉ tốn 0.45 s (3.81×) so với
  0.88 s của ProcessPool, vì không còn phải spawn 8 interpreter mỗi lần. Đây chính là phần "không song song được" mà
  Amdahl ở FINDINGS chỉ ra (s ≈ 0.33 = chi phí khởi động pool): Ray **khấu hao** nó qua nhiều lần gọi.
- **Điểm hòa vốn:** Ray tốn thêm ~9 s một lần, mỗi lô 16 task tiết kiệm 0.88 − 0.45 ≈ 0.43 s → cần ~21 lô mới lời.
  Với một job chạy một lần: dùng multiprocessing. Với dịch vụ chạy liên tục (như worker ở S3): mô hình worker sống lâu
  (Ray, hoặc pool dùng lại) thắng.
- **Shard:** cùng hàm `shard_of` (crc32) nên kết quả đúng hệt nhau (0 trùng, 0 mất, 1.02×). Ray nhanh hơn chủ yếu vì
  worker đã sẵn và danh sách kiện được `ray.put` **một lần** vào object store dùng chung, thay vì pickle cả 6000 id gửi
  riêng cho từng process qua `Process(args=...)`.

## Độ phức tạp code

| | multiprocessing (`lab/s2/distdata.py`) | Ray (`ray_stage5.py`) |
|---|---|---|
| Phân phối việc | tự tạo `ctx.Process` × N, `start`, `join` | `shard_task.remote(...)` × N |
| Gom kết quả | tự dựng `ctx.Queue`, `out.put` / `out.get` đúng N lần | `ray.get([...])` trả list theo thứ tự |
| Dữ liệu dùng chung | pickle `ids` cho từng process | `ray.put(ids)` một lần, truyền tham chiếu |
| Hàm worker | phải có tham số `out` (Queue) và tự `importlib` module shard | hàm thường + `@ray.remote`, trả giá trị |
| Chi phí ẩn | `spawn` mỗi lần chạy, guard `__main__` | daemon raylet/GCS, ~5.6 s `ray.init`, cài thêm gói ~70 MB |

Ray gọn hơn ở phía code (không có Queue, không quản lý Process), và cùng code đó chạy được trên cluster nhiều máy. Đổi
lại là một hệ thống phân tán đầy đủ chạy ngầm ngay cả khi chỉ dùng một laptop.
