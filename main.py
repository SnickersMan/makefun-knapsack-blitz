#!/usr/bin/env python3
"""Exact 0/1 knapsack batch solver for the make.fun Knapsack Blitz.

The grader runs this file once per test file:

    python3 -P -s /bot/main.py

It reads the single test file from $MAKEFUN_INPUT_DIR (default /input) and
writes answers to $MAKEFUN_OUTPUT_DIR (default /output), one line per case.

Every published case satisfies at least one of these bounds, where n is the
number of usable items (weight <= W):

  1. n * W <= 2,000,000              -> DP over capacities
  2. n * sum(values) <= 2,000,000    -> DP over values
  3. n <= 30                         -> meet in the middle
  4. sum(weights) <= W               -> every usable item fits

This file chooses the cheapest applicable exact method for each case.
Standard library only; no network, no subprocesses, no randomness.
"""

import os


LIMIT = 2_000_000


def _subset_pairs(weights, values, capacity):
    """Return (weight, value) for every subset of the given items that fits."""
    pairs = [(0, 0)]
    for w, v in zip(weights, values):
        add = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= capacity]
        pairs.extend(add)
    return pairs


def _mitm(weights, values, capacity):
    """Exact meet-in-the-middle for at most 30 usable items."""
    n = len(weights)
    mid = n // 2
    left = _subset_pairs(weights[:mid], values[:mid], capacity)
    right = _subset_pairs(weights[mid:], values[mid:], capacity)

    left.sort()
    # Keep only pairs whose value improves on every lighter pair.
    pruned = []
    best_value = -1
    for w, v in left:
        if v > best_value:
            pruned.append((w, v))
            best_value = v
    left = pruned

    # Walk the right half from heavy to light: the allowed left weight only
    # grows, so one pointer over the pruned left list is enough.
    right.sort(reverse=True)
    i = -1
    best = 0
    left_len = len(left)
    for w, v in right:
        limit = capacity - w
        while i + 1 < left_len and left[i + 1][0] <= limit:
            i += 1
        if i >= 0:
            candidate = v + left[i][1]
            if candidate > best:
                best = candidate
    return best


def _dp_capacity(weights, values, capacity):
    """Classic one-dimensional 0/1 DP over capacities."""
    dp = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for c in range(capacity, w - 1, -1):
            candidate = dp[c - w] + v
            if candidate > dp[c]:
                dp[c] = candidate
    return dp[capacity]


def _dp_value(weights, values, capacity):
    """DP over values: dp[v] is the least weight that reaches value v."""
    total_value = sum(values)
    inf = capacity + 1
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    reachable = 0
    for w, v in zip(weights, values):
        if v == 0:
            continue
        reachable += v
        for x in range(reachable, v - 1, -1):
            candidate = dp[x - v] + w
            if candidate < dp[x]:
                dp[x] = candidate
    for x in range(total_value, -1, -1):
        if dp[x] <= capacity:
            return x
    return 0


def _pareto(weights, values, capacity):
    """Exact Pareto-frontier fallback, used only outside the published bounds.

    It is correct for any input but may be exponential; every case the
    competition promises satisfies one of the four fast bounds, so this path
    exists only for defense in depth.
    """
    pairs = [(0, 0)]
    for w, v in zip(weights, values):
        add = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= capacity]
        pairs.extend(add)
        pairs.sort()
        pruned = []
        best_value = -1
        for pw, pv in pairs:
            if pv > best_value:
                pruned.append((pw, pv))
                best_value = pv
        pairs = pruned
    return max((pv for _, pv in pairs), default=0)


def _reduce_by_weight(weights, values, capacity):
    """Keep at most floor(capacity / w) best items of each weight w.

    In any feasible solution at most floor(capacity / w) items of weight w can
    appear, so an item outside the best that many of its weight class can be
    swapped for an unused better one of the same weight.  This is most useful
    when there are many items and the capacity is small.
    """
    groups = {}
    for w, v in zip(weights, values):
        group = groups.get(w)
        if group is None:
            groups[w] = [v]
        else:
            group.append(v)

    out_w = []
    out_v = []
    for w, group in groups.items():
        keep = capacity // w
        if len(group) > keep:
            group.sort(reverse=True)
            del group[keep:]
        out_w.extend([w] * len(group))
        out_v.extend(group)
    return out_w, out_v


def _choose_method(weights, values, capacity, allow_reduce=True):
    """Pick the cheapest exact method for this case."""
    n = len(weights)
    total_weight = sum(weights)
    if total_weight <= capacity:
        return "fit"

    # Many items of small weight: cap each weight class first.  The condition
    # keeps the grouping work far below the DP work it replaces.
    if allow_reduce and capacity <= 1000 and n > 4 * capacity:
        return "reduce"

    total_value = sum(values)
    capacity_cells = n * capacity
    value_cells = n * total_value

    if n <= 30:
        half = (n + 1) // 2
        mitm_cells = (1 << half) + (1 << (n - half))
        options = []
        if capacity_cells <= LIMIT:
            options.append((capacity_cells, 0, "capacity"))
        if value_cells <= LIMIT:
            options.append((value_cells * 0.7, 1, "value"))
        # A generated pair costs more than one DP cell; the factor is tuned
        # from local timings and only affects speed, never correctness.
        options.append((mitm_cells * 2.5, 2, "mitm"))
        return min(options)[2]

    if capacity_cells <= LIMIT and value_cells <= LIMIT:
        return "capacity" if capacity_cells <= value_cells * 0.75 else "value"
    if capacity_cells <= LIMIT:
        return "capacity"
    if value_cells <= LIMIT:
        return "value"
    return "pareto"


def solve_case(weights, values, capacity):
    """Solve one case.  weights/values hold usable, positive-value items."""
    n = len(weights)
    if n == 0:
        return 0

    method = _choose_method(weights, values, capacity)

    if method == "reduce":
        weights, values = _reduce_by_weight(weights, values, capacity)
        n = len(weights)
        if n == 0:
            return 0
        if sum(weights) <= capacity:
            return sum(values)
        method = _choose_method(weights, values, capacity, allow_reduce=False)
        if method == "reduce":
            method = "pareto"

    if method == "fit":
        return sum(values)
    if method == "mitm":
        return _mitm(weights, values, capacity)
    if method == "capacity":
        return _dp_capacity(weights, values, capacity)
    if method == "value":
        return _dp_value(weights, values, capacity)
    return _pareto(weights, values, capacity)


def solve_batch(data):
    """Parse a whole test batch and return one answer per case."""
    numbers = list(map(int, data.split()))
    if not numbers:
        return []

    t = numbers[0]
    pos = 1
    answers = []
    for _ in range(t):
        n = numbers[pos]
        capacity = numbers[pos + 1]
        pos += 2

        weights = []
        values = []
        add_weight = weights.append
        add_value = values.append
        for _ in range(n):
            w = numbers[pos]
            v = numbers[pos + 1]
            pos += 2
            # Zero-value items never improve an answer; items heavier than
            # the capacity can never be used.  Dropping both is exact.
            if w <= capacity and v > 0:
                add_weight(w)
                add_value(v)

        answers.append(solve_case(weights, values, capacity))
    return answers


def _find_input(input_dir):
    """Return the single case file's name from the grader's input directory."""
    names = sorted(os.listdir(input_dir))
    for name in names:
        if name.endswith(".in"):
            return name
    for name in names:
        if os.path.isfile(os.path.join(input_dir, name)):
            return name
    raise FileNotFoundError("no input file in " + input_dir)


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

    name = _find_input(input_dir)
    with open(os.path.join(input_dir, name), "rb") as handle:
        data = handle.read()

    answers = solve_batch(data)

    stem = name[:-3] if name.endswith(".in") else name
    out_path = os.path.join(output_dir, stem + ".out")
    os.makedirs(output_dir, exist_ok=True)

    text = "\n".join(map(str, answers))
    if answers:
        text += "\n"
    with open(out_path, "wb") as handle:
        handle.write(text.encode("ascii"))
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
