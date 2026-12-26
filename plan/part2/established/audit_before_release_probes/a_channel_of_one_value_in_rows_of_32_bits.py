"""Does a channel of one value change the Gaussian estimate of rows of 32 bits?

The entry R66 of plan/part2/7_audit_before_release.md is about rows of 64 bits. There the mean of many equal values
is not always that value, so a channel of one value had a standard deviation above zero and gaussian_mi() read it. A
function of the library passes rows of 32 bits to its estimator. This script scans 400 pairs of such channels, with
values between -50 and 50 on 300, 1000, 2000 and 5000 rows. It compares gaussian_mi(x, y) with the value of the same
rows without the two channels. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/a_channel_of_one_value_in_rows_of_32_bits.py

OUTPUT_BEFORE (commit b41fd5f, before step F-77)

400 pairs of channels of one value in rows of 32 bits. 0 of them change the value by more than 1e-6 nats.

OUTPUT_AFTER (step F-77)

400 pairs of channels of one value in rows of 32 bits. 0 of them change the value by more than 1e-6 nats.
"""
import warnings

import numpy as np

from neural_mi.estimators import gaussian_mi

if __name__ == '__main__':
    warnings.simplefilter('ignore')
    rng = np.random.default_rng(32)
    changed, pairs = [], 0
    for n in (300, 1000, 2000, 5000):
        a, b = (rng.standard_normal((n, 1)).astype(np.float32) for _ in range(2))
        alone = gaussian_mi(a, b)
        for _ in range(100):
            value_x, value_y = (np.float32(rng.uniform(-50, 50)) for _ in range(2))
            x = np.hstack([a, np.full((n, 1), value_x, dtype=np.float32)])
            y = np.hstack([b, np.full((n, 1), value_y, dtype=np.float32)])
            value = gaussian_mi(x, y)
            pairs += 1
            if abs(value - alone) > 1e-6:
                changed.append((n, float(value_x), float(value_y), value, alone))
    print(f"{pairs} pairs of channels of one value in rows of 32 bits. {len(changed)} of them change the value by more "
          f"than 1e-6 nats.")
    for n, value_x, value_y, value, alone in changed[:3]:
        print(f"  {n} rows, the values {value_x:.6f} and {value_y:.6f}: {value:.4f} nats against {alone:.4f} nats "
              f"without the two channels")
