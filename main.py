"""Exact minimum vertex cover: bitmask branch-and-bound with a matching
lower bound.

Input (stdin, or every /input/*.in -> /output/*.out): first integer T, then
T graphs, each "N M" followed by M edges "u v" (0-based; 1-based is detected
when a vertex equals N). Output: one line per graph, the size of a minimum
vertex cover. N <= 40.

Branching picks a maximum-degree vertex v: either v is in the cover, or all
of v's neighbours are. A greedy maximal matching on the remaining graph
lower-bounds any cover of it, which prunes the search hard.
"""

import glob
import os
import sys

sys.setrecursionlimit(10000)


def greedy_cover(adj, alive):
    """Upper bound: repeatedly take a max-degree vertex."""
    cover = 0
    rest = alive
    while True:
        best_v, best_d = -1, 0
        m = rest
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            d = bin(adj[v] & rest).count("1")
            if d > best_d:
                best_v, best_d = v, d
            m ^= lsb
        if best_d == 0:
            return cover
        cover += 1
        rest &= ~(1 << best_v)


def matching_bound(adj, alive):
    """Size of a greedy maximal matching = lower bound on the cover."""
    matched = 0
    used = 0
    m = alive
    while m:
        lsb = m & -m
        v = lsb.bit_length() - 1
        m ^= lsb
        if used >> v & 1:
            continue
        nbrs = adj[v] & alive & ~used
        if nbrs:
            u = (nbrs & -nbrs).bit_length() - 1
            used |= (1 << v) | (1 << u)
            matched += 1
    return matched


def min_cover(n, edges):
    adj = [0] * n
    for u, v in edges:
        if u == v:
            adj[u] |= 1 << u
        else:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
    # self-loops force their vertex into every cover
    forced = 0
    alive = (1 << n) - 1
    for v in range(n):
        if adj[v] >> v & 1:
            forced += 1
            alive &= ~(1 << v)
    best = [forced + greedy_cover(adj, alive)]

    def search(alive_mask, chosen):
        # strip isolated vertices
        m = alive_mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            if adj[v] & alive_mask == 0:
                alive_mask &= ~lsb
            m ^= lsb
        if alive_mask == 0:
            if chosen < best[0]:
                best[0] = chosen
            return
        if chosen + matching_bound(adj, alive_mask) >= best[0]:
            return
        # branch on a max-degree vertex
        v_best, d_best = -1, -1
        m = alive_mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            d = bin(adj[v] & alive_mask).count("1")
            if d > d_best:
                v_best, d_best = v, d
            m ^= lsb
        v = v_best
        nbrs = adj[v] & alive_mask
        # try the cheaper-looking branch first so `best` tightens early
        if bin(nbrs).count("1") <= 2:
            search(alive_mask & ~nbrs & ~(1 << v), chosen + bin(nbrs).count("1"))
            search(alive_mask & ~(1 << v), chosen + 1)
        else:
            search(alive_mask & ~(1 << v), chosen + 1)
            search(alive_mask & ~nbrs & ~(1 << v), chosen + bin(nbrs).count("1"))

    search(alive, forced)
    return best[0]


def solve_text(text):
    nums = list(map(int, text.split()))
    if not nums:
        return ""
    graphs = []
    # T-graphs format if it consumes the input exactly, else one bare graph
    def parse(with_t):
        i = 0
        t = nums[i] if with_t else 1
        i += 1 if with_t else 0
        out = []
        for _ in range(t):
            if i + 1 >= len(nums):
                return None
            n, m = nums[i], nums[i + 1]
            i += 2
            edges = []
            for _ in range(m):
                if i + 1 >= len(nums):
                    return None
                edges.append((nums[i], nums[i + 1]))
                i += 2
            out.append((n, edges))
        return out if i == len(nums) else None

    graphs = parse(True) or parse(False) or []
    lines = []
    for n, edges in graphs:
        if edges and max(max(u, v) for u, v in edges) == n:
            edges = [(u - 1, v - 1) for u, v in edges]  # 1-based input
        lines.append(str(min_cover(n, edges)))
    return "\n".join(lines) + ("\n" if lines else "")


def main():
    inputs = sorted(glob.glob("/input/*.in"))
    if inputs:
        os.makedirs("/output", exist_ok=True)
        for path in inputs:
            with open(path, encoding="utf-8") as fh:
                result = solve_text(fh.read())
            name = os.path.splitext(os.path.basename(path))[0] + ".out"
            with open(os.path.join("/output", name), "w", encoding="utf-8") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
