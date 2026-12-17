"""Futoshiki Blitz solver.

Bitmask domains per cell, queue-driven propagation (a settled value leaves
its row and column; each inequality trims the smaller cell below the
larger one's maximum and the larger cell above the smaller one's
minimum), hidden-single deduction in every row and column, then search
branching on the cell with the fewest remaining values.

Reads the batch from /input/<id>.in and writes grids to /output/<id>.out;
with no /input file it reads stdin and writes stdout (the public sample).
"""
import os
import sys

_cache = {}


def _tables(n):
    t = _cache.get(n)
    if t is None:
        peers = []
        for r in range(n):
            for c in range(n):
                peers.append(tuple(
                    [r * n + cc for cc in range(n) if cc != c] +
                    [rr * n + c for rr in range(n) if rr != r]))
        units = []
        for r in range(n):
            units.append(tuple(r * n + c for c in range(n)))
        for c in range(n):
            units.append(tuple(r * n + c for r in range(n)))
        full = (1 << (n + 1)) - 2
        lt = [0] * (n + 2)
        gt = [0] * (n + 2)
        for v in range(n + 2):
            lt[v] = (1 << v) - 2 if v >= 2 else 0
            gt[v] = full & ~((1 << (v + 1)) - 1)
        t = (peers, units, full, lt, gt)
        _cache[n] = t
    return t


def solve(n, grid, cons):
    peers, units, full, lt, gt = _tables(n)
    m = n * n
    smaller = [[] for _ in range(m)]  # smaller[i]: cells that must exceed i
    larger = [[] for _ in range(m)]   # larger[i]: cells that must be below i
    degree = [0] * m
    for a, b in cons:
        smaller[a].append(b)
        larger[b].append(a)
        degree[a] += 1
        degree[b] += 1
    dom0 = [full] * m
    for i, v in enumerate(grid):
        if v:
            dom0[i] = 1 << v

    def propagate(dom, stack):
        inq = bytearray(m)
        for i in stack:
            inq[i] = 1
        while True:
            while stack:
                i = stack.pop()
                inq[i] = 0
                d = dom[i]
                if not d:
                    return False
                if d & (d - 1) == 0:
                    for p in peers[i]:
                        dp = dom[p]
                        if dp & d:
                            dp &= ~d
                            if not dp:
                                return False
                            dom[p] = dp
                            if not inq[p]:
                                inq[p] = 1
                                stack.append(p)
                lo = (d & -d).bit_length() - 1
                hi = d.bit_length() - 1
                g = gt[lo]
                for j in smaller[i]:
                    dj = dom[j]
                    nd = dj & g
                    if nd != dj:
                        if not nd:
                            return False
                        dom[j] = nd
                        if not inq[j]:
                            inq[j] = 1
                            stack.append(j)
                l = lt[hi]
                for j in larger[i]:
                    dj = dom[j]
                    nd = dj & l
                    if nd != dj:
                        if not nd:
                            return False
                        dom[j] = nd
                        if not inq[j]:
                            inq[j] = 1
                            stack.append(j)
            # hidden singles in every row and column
            for unit in units:
                seen = 0
                dup = 0
                for i in unit:
                    d = dom[i]
                    dup |= seen & d
                    seen |= d
                if seen != full:
                    return False
                singles = seen & ~dup
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            if dom[i] != bit:
                                dom[i] = bit
                                if not inq[i]:
                                    inq[i] = 1
                                    stack.append(i)
                            break
                    else:
                        return False
            if not stack:
                return True

    def search(dom):
        best = -1
        best_key = None
        for i, d in enumerate(dom):
            c = d.bit_count()
            if c > 1:
                key = (c, -degree[i])
                if best_key is None or key < best_key:
                    best_key = key
                    best = i
                    if c == 2 and degree[i] >= 2:
                        break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            nd = dom[:]
            nd[best] = bit
            if propagate(nd, [best]):
                r = search(nd)
                if r is not None:
                    return r
        return None

    if not propagate(dom0, list(range(m))):
        return None
    sol = search(dom0)
    return [d.bit_length() - 1 for d in sol]


def main():
    in_path = None
    out_path = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_path = "/input/" + name
            out_path = "/output/" + name[:-3] + ".out"
            break
    if in_path is None and names:
        in_path = "/input/" + names[0]
        out_path = "/output/" + names[0].rsplit(".", 1)[0] + ".out"
    if in_path is not None:
        with open(in_path, "rb") as f:
            data = f.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        m = n * n
        grid = nums[pos:pos + m]
        pos += m
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        sol = solve(n, grid, cons)
        for r in range(n):
            out_lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    text = "\n".join(out_lines) + "\n"
    if out_path is not None:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
