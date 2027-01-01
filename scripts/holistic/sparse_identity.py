"""Keep links across missing times separate from consecutive measurements."""


def histories(graph, gaps):
    """Return lists of measured runs. Differentiate only within one run."""
    nxt = {}
    prev = {}
    for t, i, u, j in graph:
        if u != t + 1 or (t, i) in nxt or (u, j) in prev:
            raise ValueError("invalid measured edge")
        nxt[t, i] = (u, j)
        prev[u, j] = (t, i)
    jumps = {}
    ends = set()
    for a, b in gaps:
        if (
            a not in prev
            or a in nxt
            or b not in nxt
            or b in prev
            or b[0] <= a[0] + 1
            or a in jumps
            or b in ends
        ):
            raise ValueError("invalid gap")
        jumps[a] = b
        ends.add(b)
    for start in nxt.keys() - prev.keys() - ends:
        runs = [[start]]
        v = start
        while v in nxt or v in jumps:
            if v in jumps:
                v = jumps[v]
                runs.append([v])
            else:
                v = nxt[v]
                runs[-1].append(v)
        yield runs
