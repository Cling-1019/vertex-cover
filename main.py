"""Minimum vertex cover: exact branch-and-bound kernel.

Reads T graphs from stdin (or /input/*.in when present) and writes the
exact minimum cover size per graph. N <= 40, so a bitmask branch on a
maximum-degree vertex with a maximal-matching lower bound is plenty.
"""
import os
import sys

sys.setrecursionlimit(10000)


def solve_one(n, edges):
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    edge_list = [(u, v) for u, v in edges]

    # Greedy upper bound: repeatedly take a maximum-degree vertex.
    alive = (1 << n) - 1
    ub = 0
    tmp = alive
    while True:
        best, bestd = -1, 0
        m = tmp
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            d = bin(adj[i] & tmp).count("1")
            if d > bestd:
                best, bestd = i, d
            m ^= lsb
        if bestd == 0:
            break
        ub += 1
        tmp &= ~(1 << best)
    best_global = [ub]

    def matching_lb(alive_mask):
        used = 0
        cnt = 0
        for u, v in edge_list:
            bu, bv = 1 << u, 1 << v
            if alive_mask & bu and alive_mask & bv and not (used & bu) and not (used & bv):
                used |= bu | bv
                cnt += 1
        return cnt

    def branch(alive_mask, taken):
        if taken >= best_global[0]:
            return
        # Strip isolated vertices.
        m = alive_mask
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            if adj[i] & alive_mask == 0:
                alive_mask ^= lsb
            m ^= lsb
        if alive_mask == 0:
            if taken < best_global[0]:
                best_global[0] = taken
            return
        if taken + matching_lb(alive_mask) >= best_global[0]:
            return
        # Branch vertex: maximum degree inside alive set.
        best, bestd = -1, -1
        m = alive_mask
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            d = bin(adj[i] & alive_mask).count("1")
            if d > bestd:
                best, bestd = i, d
            m ^= lsb
        # Take best.
        branch(alive_mask & ~(1 << best), taken + 1)
        # Drop best: all its neighbours must be taken.
        neigh = adj[best] & alive_mask
        branch(alive_mask & ~(1 << best) & ~neigh, taken + bin(neigh).count("1"))

    branch(alive, 0)
    return best_global[0]


def run(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    it = iter(nums)
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it); m = next(it)
        edges = []
        for _ in range(m):
            u = next(it); v = next(it)
            if u != v:
                edges.append((u, v))
        out.append(str(solve_one(n, edges)))
    return "\n".join(out) + "\n"


def main():
    in_dir = "/input"
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if files:
            os.makedirs("/output", exist_ok=True)
            for f in files:
                with open(os.path.join(in_dir, f)) as fh:
                    result = run(fh.read())
                with open(os.path.join("/output", f[:-3] + ".out"), "w") as fh:
                    fh.write(result)
            return
    sys.stdout.write(run(sys.stdin.read()))


if __name__ == "__main__":
    main()
