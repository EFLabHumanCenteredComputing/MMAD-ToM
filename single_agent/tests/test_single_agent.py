"""Offline check (no model calls): code/analyze.py computes Acc, DR and RR (Eq. 6-8 of the paper) correctly on a small
example counted by hand.

    python3 tests/test_single_agent.py
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import analyze  # noqa: E402


def test_metrics():
    """Compare the metrics with a direct calculation."""
    # 2 questions x 3 agents x 3 rounds, counted by hand
    X = np.array([[[1, 0, 1], [1, 1, 1], [0, 1, 0]],
                  [[0, 0, 1], [1, 0, 0], [1, 1, 1]]], dtype=np.int8)
    C, R = analyze.question_counts(X, [0, 1, 2])
    m = analyze.rates(C.sum(0), R)
    # round 0: correct 4/6; round 1: 3/6; round 2: 4/6
    assert np.allclose(m["acc"], [4 / 6, 3 / 6, 4 / 6])
    # r=1: correct at 0 = 4, of which incorrect at 1 = 2 (q0a0, q1a1) -> DR 2/4; incorrect at 0 = 2, correct at 1 = 1 (q0a2) -> RR 1/2
    # r=2: correct at 1 = 3 (q0a1, q0a2, q1a2), of which incorrect at 2 = 1 (q0a2) -> DR 1/3; incorrect at 1 = 3, now correct = 2 -> RR 2/3
    assert np.isnan(m["dr"][0]) and np.allclose(m["dr"][1:], [2 / 4, 1 / 3]) and np.allclose(m["rr"][1:], [1 / 2, 2 / 3])
    print("metrics: Acc, DR, RR match the hand count")


if __name__ == "__main__":
    test_metrics()
    print("all tests passed")
