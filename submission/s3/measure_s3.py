import time, sys
t0 = time.perf_counter()
import torch
t1 = time.perf_counter()
torch.zeros(1, device="cuda"); torch.cuda.synchronize()
t2 = time.perf_counter()
sys.path.insert(0, ".")
import lab.s1.pipeline as p
state = torch.load("results/s1/ckpt_channels-last.pt", map_location="cpu", weights_only=True)
m = p.build_model(); m.load_state_dict(state)
m = p.prepare_for_inference(m, torch.device("cuda"))
x = torch.randint(0, 255, (64, 3, 32, 32), dtype=torch.uint8, device="cuda")
p.infer_step(m, x); torch.cuda.synchronize()
t3 = time.perf_counter()
print(f"cold: import torch {t1-t0:.2f}s | CUDA context {t2-t1:.2f}s | load+prepare+first batch {t3-t2:.2f}s | total {t3-t0:.2f}s")
# GPU small-batch throughput (dynamic batching reality)
for b in (1, 4, 8, 16, 64):
    xb = x[:b] if b <= 64 else x
    for _ in range(5): p.infer_step(m, xb)
    torch.cuda.synchronize(); t = time.perf_counter(); n = 50
    for _ in range(n): p.infer_step(m, xb)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / n
    print(f"gpu batch {b:3d}: {dt*1000:6.2f} ms/batch  {b/dt:8.0f} img/s")
# CPU fp32 throughput, 8 threads
torch.set_num_threads(8)
mc = p.build_model(); mc.load_state_dict(state); mc.eval()
xc = x.cpu()
with torch.no_grad():
    for b in (16, 64):
        mc(xc[:b]); t = time.perf_counter(); n = 10
        for _ in range(n): mc(xc[:b])
        dt = (time.perf_counter() - t) / n
        print(f"cpu batch {b:3d}: {dt*1000:7.1f} ms/batch  {b/dt:7.0f} img/s  (8 threads)")
