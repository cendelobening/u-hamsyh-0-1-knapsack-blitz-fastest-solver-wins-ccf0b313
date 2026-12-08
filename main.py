#!/usr/bin/env python3
"""0/1 Knapsack Blitz -- fast exact solver.

Reads the batch from /input/<id>.in, writes one answer per line to
/output/<id>.out.  Pure standard library, no network.

Per case we dispatch on the cheapest exact method the case admits:
  * every usable item fits            -> total value
  * n * W small                        -> DP over capacities
  * n * total value small              -> DP over values
  * n <= 30                            -> meet in the middle
  * otherwise                          -> Pareto-frontier DP (usually tiny)
Usable = weight <= W; value-0 items never change the optimum and are dropped.
"""

import os
import sys
from bisect import bisect_right
from itertools import accumulate, chain, islice


def cap_dp(items, W):
    """DP over capacities. dp[c] = best value with capacity exactly c (<=)."""
    dp = [0] * (W + 1)
    for w, v in items:
        if w > W:
            continue
        ndp = dp[:w]
        ndp += [b if b > a else a
                for a, b in zip(dp[w:], (x + v for x in islice(dp, W + 1 - w)))]
        dp = ndp
    return dp[W]


def val_dp(items, W):
    """DP over values. dp[x] = min weight achieving value x."""
    V = 0
    for _, v in items:
        V += v
    INF = 1 << 62
    dp = [INF] * (V + 1)
    dp[0] = 0
    for w, v in items:
        if v == 0:
            continue
        shifted = [x + w for x in dp[:V + 1 - v]]
        dp[v:] = [a if a < b else b for a, b in zip(dp[v:], shifted)]
    ans = 0
    for vv in range(V, -1, -1):
        if dp[vv] <= W:
            ans = vv
            break
    return ans


def frontier(items, W, limit=600):
    """Pareto-frontier DP. Returns None if the frontier grows past limit."""
    F = [(0, 0)]
    for w, v in items:
        if w > W:
            continue
        new = [(w0 + w, v0 + v) for w0, v0 in F if w0 + w <= W]
        if not new:
            continue
        comb = F + new
        comb.sort(key=lambda p: (p[0], -p[1]))
        vals = [vv for _, vv in comb]
        rm = accumulate(vals, max)
        # Keep a pair iff its value beats every earlier pair's value; the
        # sort puts the best value first among equal weights, so equal
        # weights keep only their max value.
        F = [(ww, vv) for (ww, vv), p in zip(comb, chain((-1,), rm))
             if vv > p]
        if len(F) > limit:
            return None
    return F[-1][1] if F else 0


def mitm(items, W):
    """Meet in the middle. n <= 30."""
    n = len(items)
    h = n // 2
    left = [(0, 0)]
    for w, v in items[:h]:
        left += [(w0 + w, v0 + v) for w0, v0 in left if w0 + w <= W]
    left.sort()
    lw = []
    lv = []
    best = -1
    for w, v in left:
        if v > best:
            best = v
            lw.append(w)
            lv.append(v)
    right = [(0, 0)]
    for w, v in items[h:]:
        right += [(w0 + w, v0 + v) for w0, v0 in right if w0 + w <= W]
    ans = 0
    for w, v in right:
        i = bisect_right(lw, W - w) - 1
        if i >= 0:
            t = v + lv[i]
            if t > ans:
                ans = t
    return ans


def solve_case(items, W):
    # Keep only usable items with positive value; value-0 items add nothing.
    use = [(w, v) for w, v in items if w <= W and v > 0]
    n = len(use)
    if n == 0:
        return 0
    tot_w = 0
    tot_v = 0
    for w, v in use:
        tot_w += w
        tot_v += v
    if tot_w <= W:
        return tot_v
    cap = n * W
    val = n * tot_v
    if n <= 30:
        # Meet in the middle is bounded; DP is cheaper only when tiny.
        if min(cap, val) <= (1 << (n // 2)) * 8:
            return cap_dp(use, W) if cap <= val else val_dp(use, W)
        # The frontier is far faster when values vary, but it explodes when
        # value is nearly proportional to weight (nearly every subset is
        # then Pareto-optimal); detect that by the value/weight ratio spread.
        rmin = None
        rmax = 0.0
        for w, v in use:
            r = v / w
            if rmin is None or r < rmin:
                rmin = r
            if r > rmax:
                rmax = r
        if rmax < rmin * 1.5:
            return mitm(use, W)
        r = frontier(use, W)
        return r if r is not None else mitm(use, W)
    if cap <= 2000000 and cap <= val:
        if W > 400 and cap > 100000:
            r = frontier(use, W)
            if r is not None:
                return r
        return cap_dp(use, W)
    if val <= 2000000:
        if tot_v > 3000 and val > 100000:
            r = frontier(use, W)
            if r is not None:
                return r
        return val_dp(use, W)
    if cap <= 2000000:
        return cap_dp(use, W)
    # Bounds guarantee one of the four holds; fall back to the frontier.
    r = frontier(use, W)
    if r is not None:
        return r
    return cap_dp(use, W) if cap <= val else val_dp(use, W)


def main():
    in_dir = sys.argv[1] if len(sys.argv) > 1 else "/input"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/output"
    names = os.listdir(in_dir)
    in_path = os.path.join(in_dir, names[0])
    stem = os.path.splitext(names[0])[0]
    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    it = iter(nums)
    nxt = it.__next__
    t = nxt()
    out = []
    for _ in range(t):
        n = nxt()
        W = nxt()
        items = [(nxt(), nxt()) for _ in range(n)]
        out.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w") as f:
        f.write("\n".join(out))
        f.write("\n")
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
