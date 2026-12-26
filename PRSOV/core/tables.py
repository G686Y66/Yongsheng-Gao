import numpy as np
import math
from dataclasses import dataclass

@dataclass(frozen=True)
class Parameters:
    norm_col: int = 511
    norm_factor: float = 1.2398
    stdp_a: float = 912.69
    stdp_tc: float = 450.88
    leakage_tc: float = 6.76775e-05
    vth: float = 4.24
    lr: float = 3.853
    step: int = 2
    ratio: float = 3.2326
    shift: float = 9.8986
    delta_tc: float = 1000000.0
    delta_time: float = 10.0
    data_min: int = 12
    data_max: int = 79
TFT_IV_5BIT = np.array([1.18e-12, -9.17146e-13, -5.907e-14, 1.66921e-12, 1.07216e-12, 5.88441e-12, 1.82208e-11, 6.46684e-11, 1.91832e-10, 5.14601e-10, 1.22993e-09, 2.23204e-09, 3.98649e-09, 6.44833e-09, 9.74386e-09, 1.45712e-08, 1.98547e-08, 2.60475e-08, 3.34353e-08, 4.18887e-08, 5.14648e-08, 6.21581e-08, 7.39866e-08, 8.71508e-08, 1.01396e-07, 1.16789e-07, 1.33471e-07, 1.5145e-07, 1.70816e-07, 1.91259e-07, 2.12756e-07, 2.3596e-07], dtype=np.float64)

def stdp(dt, p):
    return int(math.copysign(p.stdp_a * math.exp(-abs(dt) / p.stdp_tc), dt)) if dt else 0

def kernel_tables(p, steps=66):
    target = np.array([[stdp((m - t) * p.delta_time + p.shift, p) for t in range(steps)] for m in range(steps + 1)], dtype=np.int64)
    suppress = np.array([[p.ratio * stdp((t - m) * p.delta_time - p.shift, p) for t in range(steps)] for m in range(steps)], dtype=np.float64)
    current = np.maximum(TFT_IV_5BIT, 0) * p.delta_tc
    return (target, suppress, current, math.exp(-p.delta_time * p.leakage_tc))
