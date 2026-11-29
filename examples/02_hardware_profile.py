import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""硬件画像对比。"""
from wideforge import ascend_910c, nvidia_h100

for hw in (ascend_910c(), nvidia_h100()):
    print(f"{hw.name}:")
    print(f"  矩阵 {hw.matrix_tflops:.0f} TFLOPs / 向量 {hw.vector_tflops:.0f} TFLOPs")
    print(f"  带宽 {hw.mem_bandwidth_gbps:.0f} GB/s / Roofline 拐点 {hw.ridge_point:.1f} flops/byte")
    print(f"  矩阵/向量比 {hw.compute_bound_ratio:.1f}x（越大越「矩阵强、向量弱」）")
