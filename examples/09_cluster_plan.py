import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""8192 卡并行切分。"""
from wideforge import plan_parallelism, estimate_training, xing41_preview, ascend_910c

plan = plan_parallelism(8192, 45, 256)
print(f"8192 卡切分: dp={plan.dp} tp={plan.tp} pp={plan.pp} ep={plan.ep} 合法={plan.valid}")
est = estimate_training(xing41_preview(), ascend_910c(), tokens_per_step=8 * 4096)
print(f"训练预估: 吞吐={est.throughput:.0f} tok/s, MFU={est.mfu:.2%}, 空泡={est.bubble_ratio:.1%}")
