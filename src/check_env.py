"""Step 01: check that Python, PyTorch and the GPU are working."""
import sys
import platform

import torch

print("Python :", sys.version.split()[0], "|", platform.system(), platform.release())
print("PyTorch:", torch.__version__)
print("CUDA build in PyTorch:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if device.type == "cuda":
    props = torch.cuda.get_device_properties(0)
    print("GPU name:", props.name)
    print(f"GPU memory: {props.total_memory / 1024**3:.1f} GB")
    print("Compute capability:", f"{props.major}.{props.minor}")


# ---- tiny test: one matrix multiply on the chosen device ----
if __name__ == "__main__":
    torch.manual_seed(0)
    a = torch.randn(2, 3, device=device)   # shape (2, 3)
    b = torch.randn(3, 4, device=device)   # shape (3, 4)
    c = a @ b                              # shape (2, 4)
    assert c.shape == (2, 4), c.shape
    print("Matmul OK:", tuple(a.shape), "@", tuple(b.shape), "->", tuple(c.shape), "on", c.device)
