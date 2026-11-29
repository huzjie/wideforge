import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""MLA KV 压缩基准。"""
from wideforge import kv_compression_ratio

for latent in (256, 512, 1024):
    r = kv_compression_ratio(4096, latent)
    print(f"latent={latent:>4}: 压缩比 {r:>5.1f}x")
