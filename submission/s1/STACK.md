# S1 · STACK — từ phần cứng đến framework trên máy tôi

Nguồn: [`results/env.json`](../../results/env.json) (`python run.py check env`), `nvidia-smi`, và
[`verification_ladder.txt`](verification_ladder.txt). Môi trường: **GPU local** trên laptop Windows 11, tôi tự cài
PyTorch bản CUDA vào venv của repo (driver có sẵn từ nhà sản xuất).

## Chuỗi stack

```
┌──────────────────────────────────────────────────────────────────────────┐
│ Code lab              lab/s1/pipeline.py (ResNet-18, fp16 autocast, channels_last)
├──────────────────────────────────────────────────────────────────────────┤
│ Framework             PyTorch 2.11.0+cu128 · torchvision 0.26.0+cu128     │  ← .venv/, pip wheel
│                       wheel chứa kernel biên dịch sẵn cho sm_75 … sm_120 │
├──────────────────────────────────────────────────────────────────────────┤
│ Thư viện GPU          cuDNN 9.19 (91900) · cuBLAS                         │  ← đóng gói SẴN trong wheel
│ CUDA runtime          12.8                                                │  ← đóng gói SẴN trong wheel
├──────────────────────────────────────────────────────────────────────────┤
│ NVIDIA driver         591.66 (WDDM, Windows) — hỗ trợ CUDA tối đa 13.1   │  ← cài cấp hệ thống
├──────────────────────────────────────────────────────────────────────────┤
│ Phần cứng             GeForce RTX 3050 6GB Laptop GPU                     │
│                       Ampere, compute capability 8.6 (sm_86), 6 GB VRAM  │
│                       tensor core fp16/bf16 · PCIe tới CPU 8 luồng (AMD64)│
└──────────────────────────────────────────────────────────────────────────┘
```

Mỗi tầng làm gì:
- **Driver** (kernel-mode + `nvcuda.dll`) nói chuyện trực tiếp với phần cứng: cấp phát bộ nhớ GPU, nạp và lập lịch kernel.
  Nó quyết định **CUDA runtime cao nhất** chạy được: ở đây 13.1.
- **CUDA runtime 12.8 + cuDNN + cuBLAS** là thư viện user-space mà PyTorch gọi (conv, matmul…). Chúng nằm **trong wheel**
  PyTorch, nên tôi không cần cài CUDA Toolkit riêng — chỉ cần driver đủ mới (13.1 ≥ 12.8).
- **PyTorch** chứa mã máy (SASS) đã biên dịch sẵn cho một danh sách kiến trúc: `torch.cuda.get_arch_list()` =
  `sm_75, sm_80, sm_86, sm_90, sm_100, sm_120` → có đúng `sm_86` của GPU tôi.

Verification ladder (từ dưới lên, mỗi bậc chỉ chạy khi bậc dưới đạt): `nvidia-smi` thấy GPU và driver → `torch.version.cuda`
= 12.8, cuDNN 91900 → `torch.cuda.is_available() = True`, capability (8, 6) → matmul 4096×4096 chạy trên GPU:
fp32 3.8 TFLOPS, fp16 6.6 TFLOPS (tensor core), kết quả hữu hạn.

## Câu 1 · Wheel build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ: driver của tôi hỗ trợ tối đa CUDA 13.1; nếu cài một wheel build cho CUDA runtime mới hơn (giả sử 13.2), hoặc giữ
wheel cu128 trên một máy có driver cũ chỉ hỗ trợ tới 12.4:

- `import torch` vẫn chạy (wheel chỉ là file Python + DLL), nhưng `torch.cuda.is_available()` trả **False** kèm cảnh báo
  kiểu *"The NVIDIA driver on your system is too old (found version …)"*; gọi `.cuda()` thì lỗi
  *"CUDA driver version is insufficient for CUDA runtime version"* (`cudaErrorInsufficientDriver`).
- **Tầng lỗi:** ranh giới **driver ↔ CUDA runtime**. Runtime trong wheel yêu cầu API của driver mới hơn cái đang có.
  Code, PyTorch và GPU đều không sai. Sửa bằng cách nâng driver, hoặc chọn wheel build cho CUDA cũ hơn (cu126, cu118).
  Lưu ý: chiều ngược lại thì không sao — driver mới chạy được runtime cũ (như máy tôi: driver 13.1, runtime 12.8).

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU của tôi (`sm_86`)

- `sm_90` là Hopper (H100). GPU của tôi là Ampere `sm_86` — **cũ hơn**.
- Mã máy SASS chỉ chạy trên đúng "họ" kiến trúc nó được biên dịch cho; SASS `sm_90` không chạy được trên `sm_86`.
  Đường lùi duy nhất là **PTX** (mã trung gian) được driver JIT-compile lúc chạy, nhưng PTX chỉ JIT được **lên** GPU có
  compute capability **bằng hoặc cao hơn** target của nó. PTX `compute_90` không thể hạ xuống 8.6.
- Kết quả: `torch.cuda.is_available()` vẫn **True** (driver thấy GPU), PyTorch có thể cảnh báo GPU không tương thích, và
  kernel đầu tiên chạy sẽ lỗi *"CUDA error: no kernel image is available for execution on the device"*.
- **Tầng lỗi:** giữa **framework/thư viện (binary đã biên dịch) ↔ phần cứng**. Sửa: dùng image build kèm `sm_86` (hoặc PTX
  thấp hơn, ví dụ `compute_80`), như wheel PyTorch tôi đang dùng (`sm_75 … sm_120`).
- Liên hệ thực tế: danh sách của wheel tôi bắt đầu từ `sm_75` — một GPU P100 (`sm_60`) cũng sẽ gặp đúng lỗi này với wheel này.
