"""
Standalone colleague-ready verification runner for `mlx-tachyon`.

Runs the full correctness unit test suite with elementwise error distributions
(bias, stddev, NSR, p50/p95/p99/p99.9, max|err|, rel L2, cosine similarity),
multi-seed 95% CI error bars, and raw-value spot checks (first 10, mid 10, last 10
entries vs regular Metal `mx.matmul` and CPU `float64`).

Usage:
    python3 -m tests.verify_report
    python3 -m tests.verify_report --large --seeds 5
"""

import argparse
import os
import sys
import unittest


def main():
    ap = argparse.ArgumentParser(description="Run mlx-tachyon correctness & error-bar verification suite.")
    ap.add_argument("--large", action="store_true", help="Include 6144x6144x12288 exact Smirnov & 9216^3 ultra tests.")
    ap.add_argument("--seeds", type=int, default=5, help="Number of random seeds for multi-seed 95%% CI error bars.")
    ap.add_argument("--hide-samples", action="store_true", help="Hide first/mid/last 10 raw value spot-check tables.")
    args = ap.parse_args()

    if args.large:
        os.environ["TACHYON_TEST_LARGE"] = "1"
    os.environ["TACHYON_TEST_SEEDS"] = str(args.seeds)
    if args.hide_samples:
        os.environ["TACHYON_HIDE_SAMPLES"] = "1"

    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=os.path.dirname(__file__), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
