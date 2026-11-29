import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""DSA 稀疏注意力：每个查询关注多少位置。"""
from wideforge import DSAConfig, DSA

dsa = DSA(DSAConfig())
print("DSA 稀疏注意力（每个查询关注的位置数）:")
for seq in (1024, 4096, 16384, 65536, 262144, 1048576):
    att = dsa.attended_count(seq)
    print(f"  seq={seq:>7}: 关注 {att:>6} / {seq} ({att/seq:.1%})")
