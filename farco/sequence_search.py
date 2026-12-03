"""Exact-delta neighbourhood search on fixed route fleets, with Vidal's optional SWAP* move."""

from collections import Counter
import time
import numpy as np

EPS = 1e-7


def length(routes, d):
    return sum(float(d[np.asarray([0] + list(r)), np.asarray(list(r) + [0])].sum()) for r in routes)


def edges(r):
    return np.asarray([0] + list(r), dtype=int), np.asarray(list(r) + [0], dtype=int)


def insertion(nodes, r, d):
    a, b = edges(r)
    return d[np.asarray(nodes)[:, None], a] + d[np.asarray(nodes)[:, None], b] - d[a, b]


def two_opt(r, d):
    a = np.asarray([0] + list(r) + [0])
    left, right = np.triu_indices(len(r), 1)
    delta = (
        d[a[left], a[right + 1]]
        + d[a[left + 1], a[right + 2]]
        - d[a[left], a[left + 1]]
        - d[a[right + 1], a[right + 2]]
    )
    if not len(delta):
        return (0.0, None)
    k = int(delta.argmin())
    return float(delta[k]), ("two_opt", int(left[k]), int(right[k]))


def relocation(a, b, d, capacity, k):
    if len(a) <= k or len(b) + k > capacity:
        return (0.0, None)
    aa = np.asarray([0] + list(a) + [0])
    x = np.arange(len(a) - k + 1)
    first, last = aa[x + 1], aa[x + k]
    removal = d[aa[x], aa[x + k + 1]] - d[aa[x], first] - d[last, aa[x + k + 1]]
    bl, br = edges(b)
    delta = removal[:, None] + d[first[:, None], bl] + d[last[:, None], br] - d[bl, br]
    # Internal segment edges stay unchanged and cancel in the two-route delta.
    ix, gap = np.unravel_index(int(delta.argmin()), delta.shape)
    return float(delta[ix, gap]), ("relocate", int(ix), int(gap), k)


def swap_plain(a, b, d):
    ax, bx = np.asarray(a), np.asarray(b)
    ap, an = np.asarray([0] + a[:-1]), np.asarray(a[1:] + [0])
    bp, bn = np.asarray([0] + b[:-1]), np.asarray(b[1:] + [0])
    delta = (
        d[ap[:, None], bx]
        + d[bx[None, :], an[:, None]]
        - d[ap, ax][:, None]
        - d[ax, an][:, None]
        + d[bp[None, :], ax[:, None]]
        + d[ax[:, None], bn]
        - d[bp, bx]
        - d[bx, bn]
    )
    i, j = np.unravel_index(int(delta.argmin()), delta.shape)
    return float(delta[i, j]), ("swap", int(i), int(j))


def two_opt_star(a, b, d, capacity):
    ap, an = edges(a)
    bp, bn = edges(b)
    i, j = np.arange(len(a) + 1)[:, None], np.arange(len(b) + 1)[None, :]
    na, nb = i + len(b) - j, j + len(a) - i
    valid = (na > 0) & (nb > 0) & (na <= capacity) & (nb <= capacity)
    delta = d[ap[:, None], bn] + d[bp[None, :], an[:, None]] - d[ap, an][:, None] - d[bp, bn]
    delta = np.where(valid, delta, np.inf)
    x, y = np.unravel_index(int(delta.argmin()), delta.shape)
    return float(delta[x, y]), ("two_opt_star", int(x), int(y))


def after_removal_insert(nodes, target, d):
    """All node x removed-target-node insertion costs via the top-three theorem."""
    costs = insertion(nodes, target, d)
    order = np.argsort(costs, axis=1, kind="stable")[:, :3]
    best3 = np.take_along_axis(costs, order, axis=1)
    removed = np.arange(len(target))[None, :, None]
    valid = (order[:, None, :] != removed) & (order[:, None, :] != removed + 1)
    surviving = np.where(valid, best3[:, None, :], np.inf).min(axis=2)
    prev, nxt = np.asarray([0] + target[:-1]), np.asarray(target[1:] + [0])
    collapsed = (
        d[np.asarray(nodes)[:, None], prev] + d[np.asarray(nodes)[:, None], nxt] - d[prev, nxt]
    )
    return np.minimum(surviving, collapsed)


def swap_star(a, b, d):
    ai, bi = np.asarray(a), np.asarray(b)
    ap, an = np.asarray([0] + a[:-1]), np.asarray(a[1:] + [0])
    bp, bn = np.asarray([0] + b[:-1]), np.asarray(b[1:] + [0])
    remove_a = d[ap, an] - d[ap, ai] - d[ai, an]
    remove_b = d[bp, bn] - d[bp, bi] - d[bi, bn]
    delta = (
        after_removal_insert(a, b, d)
        + after_removal_insert(b, a, d).T
        + remove_a[:, None]
        + remove_b
    )
    i, j = np.unravel_index(int(delta.argmin()), delta.shape)
    return float(delta[i, j]), ("swap_star", int(i), int(j))


def apply_pair(a, b, move, d):
    a, b = list(a), list(b)
    op, x, y, *other = move
    if op == "relocate":
        k = other[0]
        segment = a[x : x + k]
        del a[x : x + k]
        b[y:y] = segment
    elif op == "swap":
        a[x], b[y] = b[y], a[x]
    elif op == "two_opt_star":
        a, b = a[:x] + b[y:], b[:y] + a[x:]
    elif op == "swap_star":
        u, v = a.pop(x), b.pop(y)
        ga = int(insertion([v], a, d)[0].argmin())
        gb = int(insertion([u], b, d)[0].argmin())
        a.insert(ga, v)
        b.insert(gb, u)
    else:
        raise ValueError(op)
    return a, b


def pair_best(a, b, d, capacity, with_star):
    candidates = []
    for k in (1, 2):
        val, move = relocation(a, b, d, capacity, k)
        if move:
            candidates.append((val, False, move))
        val, move = relocation(b, a, d, capacity, k)
        if move:
            candidates.append((val, True, move))
    for function in (swap_plain,):
        val, move = function(a, b, d)
        candidates.append((val, False, move))
    val, move = two_opt_star(a, b, d, capacity)
    candidates.append((val, False, move))
    if with_star:
        val, move = swap_star(a, b, d)
        candidates.append((val, False, move))
    return min(candidates, key=lambda item: item[0])


def search(routes, d, capacity, deadline, with_star):
    routes = [list(r) for r in routes]
    required = Counter(x for r in routes for x in r)
    cache, accepted, checks, improvements = {}, 0, 0, []
    initial = length(routes, d)
    cost = initial
    stop = "time_cap"
    while time.perf_counter() < deadline:
        best = (0.0, None)
        timed_out = False
        for i in range(len(routes)):
            if time.perf_counter() >= deadline:
                timed_out = True
                break
            key = (i, i)
            if key not in cache:
                cache[key] = two_opt(routes[i], d)
                checks += 1
            val, move = cache[key]
            if val < best[0] - EPS:
                best = (val, (i, i, False, move))
            for j in range(i + 1, len(routes)):
                if time.perf_counter() >= deadline:
                    timed_out = True
                    break
                key = (i, j)
                if key not in cache:
                    cache[key] = pair_best(routes[i], routes[j], d, capacity, with_star)
                    checks += 1
                val, reverse, move = cache[key]
                if val < best[0] - EPS:
                    best = (val, (i, j, reverse, move))
            if timed_out:
                break
        # A partially scanned neighborhood can still yield a verified improvement.
        if best[1] is None:
            stop = "time_cap" if timed_out else "local_optimum"
            break
        delta, (i, j, reverse, move) = best
        before = length([routes[i]] if i == j else [routes[i], routes[j]], d)
        if i == j:
            _, x, y = move
            routes[i][x : y + 1] = reversed(routes[i][x : y + 1])
        elif reverse:
            routes[j], routes[i] = apply_pair(routes[j], routes[i], move, d)
        else:
            routes[i], routes[j] = apply_pair(routes[i], routes[j], move, d)
        after = length([routes[i]] if i == j else [routes[i], routes[j]], d)
        assert abs((after - before) - delta) < 1e-6, (move, after - before, delta)
        assert after < before - EPS
        assert all(0 < len(r) <= capacity for r in routes)
        assert Counter(x for r in routes for x in r) == required
        cost += after - before
        accepted += 1
        improvements.append(
            dict(operator=move[0], gain=before - after, at_wall_clock=time.perf_counter())
        )
        cache = {key: value for key, value in cache.items() if not set(key).intersection((i, j))}
    assert abs(length(routes, d) - cost) < 1e-5
    return routes, dict(
        initial_length=initial,
        final_length=length(routes, d),
        accepted=accepted,
        evaluated_blocks=checks,
        stop=stop,
        improvements=improvements,
    )
