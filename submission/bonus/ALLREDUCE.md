# Bonus · gloo all-reduce vs công thức ring

**Lệnh:** `python submission/bonus/gloo_allreduce.py` (từ root repo) → [`results/bonus/gloo_allreduce.json`](../../results/bonus/gloo_allreduce.json).
Máy: laptop Windows 11, 8 CPU logic, PyTorch 2.11.0, backend **gloo trên CPU**, các rank chạy bằng `spawn`, mỗi rank 1 luồng
torch. Mỗi điểm là median của 10 lần (sau 3 lần khởi động), lấy rank chậm nhất mỗi lần. Kết quả all-reduce được kiểm tra đúng
(`x = N^k` sau k lần cộng).

## Mô hình

Ring all-reduce = reduce-scatter + all-gather, mỗi pha N−1 bước, mỗi bước gửi S/N byte cho hàng xóm:

```
T_ring(N, S) ≈ 2(N−1)·α  +  2(N−1)/N · S / B
```

- **B** đo bằng `send`/`recv` một chiều giữa 2 rank qua cùng transport gloo: **B ≈ 1.83 GB/s** (median 4/16/64 MB).
- **α** đo bằng all-reduce 1 phần tử: 236 µs (N=2) → α ≈ 118 µs/bước; 653 µs (N=4) → α ≈ 109 µs/bước.

## Kết quả (lần chạy cuối, cũng là lần trong JSON)

| N | S | Đo | Ring dự đoán | Đo / dự đoán | busbw = 2(N−1)/N·S/T |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 MB | 14.63 ms | 0.81 ms | 18.1 | 0.07 GB/s |
| 2 | 4 MB | 15.91 ms | 2.53 ms | 6.3 | 0.26 GB/s |
| 2 | 16 MB | 93.25 ms | 9.40 ms | 9.9 | 0.18 GB/s |
| 2 | 64 MB | 413.92 ms | 36.90 ms | 11.2 | 0.16 GB/s |
| 4 | 1 MB | 2.30 ms | 1.51 ms | 1.5 | 0.68 GB/s |
| 4 | 4 MB | 10.37 ms | 4.09 ms | 2.5 | 0.61 GB/s |
| 4 | 16 MB | 46.05 ms | 14.40 ms | 3.2 | 0.55 GB/s |
| 4 | 64 MB | 177.51 ms | 55.65 ms | 3.2 | 0.57 GB/s |

Hai lần chạy trước (cùng script, chưa có phép đo hai chiều) cho cùng hình dạng: N=2 64 MB 390 / 415 ms, N=4 64 MB 210 / 224 ms.

## Đọc kết quả

**1. Với N = 4, dạng của công thức đúng, hằng số sai ~3×.** Thời gian tăng tuyến tính theo S (16 → 64 MB: ×3.85, công
thức ×3.9), nên phần băng thông chiếm ưu thế đúng như mô hình. Nhưng busbw chỉ ~0.57 GB/s thay vì B = 1.83 GB/s. Lý do:
B đo khi **chỉ 1 cặp** truyền một chiều; trong ring, **4 rank vừa gửi vừa nhận cùng lúc** và đều đi qua cùng bộ nhớ +
TCP loopback của một máy, nên băng thông chia nhau. Ngoài ra reduce-scatter phải **cộng** (N−1)/N·S số float trên CPU 1
luồng mỗi rank — chi phí tính toán mà công thức thuần truyền thông không có.

**2. Với N = 2, đo chậm hơn công thức 6–18× và còn chậm hơn N = 4 — vì gửi hai chiều cùng lúc trên Windows loopback.**
Với 2 rank, mỗi bước ring là **hai rank trao đổi đồng thời với nhau trên cùng một cặp kết nối**. Tôi đo riêng:

| S | Một chiều (`send`/`recv`) | Hai chiều cùng lúc (`isend`+`irecv` cả hai rank) |
|---:|---:|---:|
| 1 MB | 0.56 ms | **14.64 ms** |
| 4 MB | 1.45 ms | **14.85 ms** |
| 16 MB | 14.84 ms | 23.42 ms |
| 64 MB | 36.66 ms | 69.68 ms |

Trao đổi hai chiều 1 MB và 4 MB đều kẹt ở **~15 ms** — trùng với chu kỳ timer mặc định của Windows (15.6 ms). Mỗi lần trao
đổi đồng thời phải chờ khoảng một nhịp timer (TCP loopback chờ ACK/bộ đệm gửi đầy). All-reduce N=2 của gloo chia tensor
thành nhiều mẩu, mỗi mẩu là một lần trao đổi như vậy → 64 MB tốn ~27 lần ~15 ms ≈ 410 ms, khớp với 414 ms đo được.
Với N = 4, mỗi rank gửi sang phải và nhận từ trái — **hai kết nối khác nhau**, không bị kiểu kẹt này, nên N=4 nhanh hơn N=2.

**3. Bài học:** công thức ring giả định mỗi liên kết là full-duplex và độc lập. Trên một laptop, "mạng" là bộ nhớ và TCP
loopback dùng chung, nên dạng tuyến tính theo S vẫn đúng nhưng hằng số B phải đo **trong đúng kiểu lưu lượng** (nhiều
rank, hai chiều). Với cluster thật (NCCL qua NVLink/InfiniBand), mỗi liên kết full-duplex riêng nên công thức sát hơn nhiều.

## Giới hạn

- Một máy, không phải mạng thật; B là băng thông loopback, không phải NIC.
- Tôi chưa thử tăng độ phân giải timer của Windows hay đổi `GLOO_SOCKET_IFNAME`/transport để xác nhận nguyên nhân 15 ms;
  kết luận dựa trên phép đo hai chiều ở trên.
