"""Offline checks of the vote (no model): python test_vote.py"""
from vote import pair_id, same, vote

T, N = True, False
# closed answers
assert vote("gsm8k", 1, 0, "final", [("18", T), ("18.0", T), ("3", N)]) == {"pick": 0, "correct": T, "kind": "2 same", "expected": 1.0} \
    or vote("gsm8k", 1, 0, "final", [("18", T), ("18.0", T), ("3", N)])["pick"] == 1
assert vote("gsm8k", 1, 0, "final", [("5", N), ("18", T), ("5", N)])["correct"] is False          # wrong majority wins
assert same("gsm8k", 0, "1,200", "$1200", None) and not same("gsm8k", 0, "12", "21", None)
assert vote("mmlupro", 1, 0, "final", [("a", T), ("A ", T), ("A", T)])["kind"] == "3 same"
d = [("A", N), ("B", T), ("C", N)]
picks = [vote("commonsenseqa", i, 0, "final", d)["pick"] for i in range(3000)]
assert picks == [vote("commonsenseqa", i, 0, "final", d)["pick"] for i in range(3000)]             # repeatable
assert all(900 < picks.count(k) < 1100 for k in range(3))                                          # even
assert abs(vote("commonsenseqa", 1, 0, "final", d)["expected"] - 1 / 3) < 1e-9
# missing answers
assert vote("gsm8k", 1, 0, "final", [(None, N), (None, N), ("7", T)]) == {"pick": 2, "correct": T, "kind": "all different", "expected": 1.0}
assert vote("gsm8k", 1, 0, "final", [(None, N)] * 3)["correct"] is False
# CS1QA by meaning; a pair has one id in either order
assert pair_id(3, "x", "y ") == pair_id(3, "y", "x") != pair_id(4, "x", "y")
lab = {pair_id(3, "x", "y"): True, pair_id(3, "x", "z"): False, pair_id(3, "y", "z"): False}
s = [("x", T), ("y", T), ("z", N)]
assert vote("cs1qa", 3, 0, "final", s, lab)["correct"] and vote("cs1qa", 3, 0, "final", s, lab)["kind"] == "2 same"
lab[pair_id(3, "y", "z")] = True                                                                   # y matches both
assert vote("cs1qa", 3, 0, "final", s, lab)["pick"] == 1
assert vote("cs1qa", 3, 0, "final", s, {k: None for k in lab})["kind"] == "all different"          # unreadable = different
try:
    vote("cs1qa", 3, 0, "final", s, {}); raise SystemExit("a missing label must stop the vote")
except KeyError:
    pass
print("ALL TESTS PASSED")
