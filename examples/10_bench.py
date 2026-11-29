import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""完整基准 + 硬校验。"""
from wideforge import xing41_preview, ascend_910c, run_bench
from wideforge.bench import format_bench

print(format_bench(run_bench(xing41_preview(), ascend_910c())))
