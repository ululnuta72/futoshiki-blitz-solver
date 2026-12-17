import os

# Futoshiki solver: bitmask domains, queue-driven propagation
# (singletons leave their row/column, inequalities push bounds),
# hidden singles in every row/column, MRV branching.

_cache = {}


def tables(n):
    t = _cache.get(n)
    if t is None:
        peers = []
        for r in range(n):
            for c in range(n):
                p = [r * n + k for k in range(n) if k != c]
                p += [k * n + c for k in range(n) if k != r]
                peers.append(p)
        units = [[r * n + k for k in range(n)] for r in range(n)]
        units += [[k * n + c for k in range(n)] for c in range(n)]
        t = (peers, units, (1 << (n + 1)) - 2)
        _cache[n] = t
    return t


def propagate(dom, done, stack, peers, units, full, smaller, larger):
    """Shrink domains to a fixed point. stack holds changed cells.
    Returns False on contradiction."""
    while True:
        while stack:
            i = stack.pop()
            d = dom[i]
            if d == 0:
                return False
            if d & (d - 1) == 0 and not done[i]:
                done[i] = 1
                bit = ~d
                for p in peers[i]:
                    nd = dom[p] & bit
                    if nd != dom[p]:
                        if nd == 0:
                            return False
                        dom[p] = nd
                        stack.append(p)
            # i < j  =>  j > min(i);  k < i  =>  k < max(i)
            lo = (d & -d).bit_length() - 1
            hi = d.bit_length() - 1
            if lo > 1:
                keep = ~((1 << (lo + 1)) - 1)
                for j in larger[i]:
                    nd = dom[j] & keep
                    if nd != dom[j]:
                        if nd == 0:
                            return False
                        dom[j] = nd
                        stack.append(j)
            for k in smaller[i]:
                keep = (1 << hi) - 1
                nd = dom[k] & keep
                if nd != dom[k]:
                    if nd == 0:
                        return False
                    dom[k] = nd
                    stack.append(k)
        # hidden singles: a value that fits one cell of a unit goes there
        changed = False
        for unit in units:
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full:
                return False
            hidden = once & ~twice
            while hidden:
                bit = hidden & -hidden
                hidden ^= bit
                for i in unit:
                    if dom[i] & bit:
                        if dom[i] != bit:
                            dom[i] = bit
                            stack.append(i)
                            changed = True
                        break
        if not changed:
            return True


def search(dom, done, peers, units, full, smaller, larger):
    # pick the undecided cell with fewest values (MRV)
    best = -1
    best_count = 99
    best_degree = -1
    for i, d in enumerate(dom):
        c = d.bit_count()
        if 1 < c <= best_count:
            degree = len(smaller[i]) + len(larger[i])
            if c < best_count or degree > best_degree:
                best = i
                best_count = c
                best_degree = degree
    if best < 0:
        return dom
    d = dom[best]
    while d:
        bit = 1 << (d.bit_length() - 1)
        d ^= bit
        nd = dom[:]
        nd[best] = bit
        n_done = bytearray(done)
        if propagate(nd, n_done, [best], peers, units, full, smaller, larger):
            got = search(nd, n_done, peers, units, full, smaller, larger)
            if got is not None:
                return got
    return None


def solve(n, givens, ineqs):
    peers, units, full = tables(n)
    smaller = [[] for _ in range(n * n)]
    larger = [[] for _ in range(n * n)]
    for a, b in ineqs:
        larger[a].append(b)
        smaller[b].append(a)
    # chain bounds: longest run of inequalities below / above each cell
    dom = [full] * (n * n)
    for i, v in enumerate(givens):
        if v:
            dom[i] = 1 << v
    done = bytearray(n * n)
    if not propagate(dom, done, list(range(n * n)), peers, units, full,
                     smaller, larger):
        return None
    return search(dom, done, peers, units, full, smaller, larger)


def run(data):
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        dom = solve(n, givens, ineqs)
        for r in range(n):
            row = dom[r * n:(r + 1) * n]
            out.append(" ".join(str(d.bit_length() - 1) for d in row))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            with open(os.path.join(in_dir, name), "rb") as f:
                data = f.read()
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
                f.write(run(data))


if __name__ == "__main__":
    main()
