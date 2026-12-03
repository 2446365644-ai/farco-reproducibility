"""Allocation-light insertion argmin with unchanged costs and lexicographic ties.

The ordinary algorithm and RNG remain untouched.  This is an isolated runtime
patch, not an edit to the canonical FARCO source.
"""

from farco.kernels import local_alns as native
from farco.kernels import quote_workers as engine

ORIGINAL_INSERT = native._best_insertion
ORIGINAL_INITIALIZER = engine._initialize_worker


def insertion(partial, token, planning_xy, depot_xy):
    # A repeated token uses the general insertion evaluator.
    if token in partial:
        return ORIGINAL_INSERT(partial, token, planning_xy, depot_xy)
    if not partial:
        return ORIGINAL_INSERT(partial, token, planning_xy, depot_xy)
    n = len(partial)
    point = planning_xy[token]
    distance = native._distance
    to_depot = distance(depot_xy, point)
    left = planning_xy[partial[0]]
    to_left = distance(point, left)
    best_position = 0
    best_delta = to_depot + to_left - distance(depot_xy, left)
    for index in range(1, n):
        right = planning_xy[partial[index]]
        to_right = distance(point, right)
        # Euclidean distance is symmetric; the previous right-distance is
        # exactly the next left-distance.  The + then - order is unchanged.
        delta = to_left + to_right - distance(left, right)
        if delta < best_delta or (delta == best_delta and partial[best_position] < token):
            best_delta = delta
            best_position = index
        left = right
        to_left = to_right
    delta = to_left + to_depot - distance(left, depot_xy)
    if delta < best_delta or (delta == best_delta and partial[best_position] < token):
        best_position = n
    return partial[:best_position] + (token,) + partial[best_position:]


def initialize_worker():
    ORIGINAL_INITIALIZER()
    install()


def install():
    native._best_insertion = insertion
    engine._initialize_worker = initialize_worker


def uninstall():
    native._best_insertion = ORIGINAL_INSERT
    engine._initialize_worker = ORIGINAL_INITIALIZER
