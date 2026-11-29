import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""MLA KV 压缩收益。"""
from wideforge import kv_compression_ratio

q, d = 4096, 512
r = kv_compression_ratio(q, d)
print(f"MLA KV 压缩比 = 2*{q}/{d} = {r:.1f}x")
for seq in (4096, 65536, 262144, 1048576):
    full = 2 * q * 2 * seq / (1 << 30)
    latent = d * 2 * seq / (1 << 30)
    print(f"  seq={seq:>7}: {full:>6.1f} GiB -> {latent:>6.2f} GiB (省 {full-latent:>6.1f} GiB)")
