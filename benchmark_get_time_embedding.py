import torch
import time
import sys
import os

# Add the 'sd' directory to the path so we can import from it
sys.path.append(os.path.join(os.getcwd(), 'sd'))

from pipeline import get_time_embedding

def benchmark():
    timesteps = torch.linspace(0, 1000, 50)

    # (160,)
    freqs = torch.pow(10000, -torch.arange(start=0, end=160, dtype=torch.float32) / 160)

    # Warmup
    for t in timesteps:
        _ = get_time_embedding(t.item(), freqs)

    start_time = time.time()
    iterations = 10000
    for _ in range(iterations):
        for t in timesteps:
            _ = get_time_embedding(t.item(), freqs)
    end_time = time.time()

    total_time = end_time - start_time
    print(f"Total time for {iterations} iterations of 50 timesteps: {total_time:.4f} seconds")
    print(f"Average time per get_time_embedding call: {total_time / (iterations * 50) * 1e6:.4f} microseconds")

if __name__ == "__main__":
    benchmark()
