"""Project a route worker's input onto the fields its deterministic bid uses."""

from dataclasses import replace
from farco.kernels import initial_route_pool as scale
from farco.kernels.route_bids import EvaluatedRouteBidRequest
from farco import ownership as ledger

ORIGINAL_EVALUATE = scale.ScaleUnifiedRoutePool.evaluate
STATS = {"logical_requests": 0, "original_task_records": 0, "projected_task_records": 0}


def project(request):
    view = request.view
    tokens = tuple(dict.fromkeys(request.covered_tokens))
    # Only use the reduction after the original-owner ledger has been
    # validated and made immutable by the scoped runtime.  Other callers keep
    # the unmodified evaluator path and its original validation semantics.
    if not isinstance(view.original_owner_by_token, ledger.FrozenOwnerMap):
        return request
    own = {t: view.own_private_tasks[t] for t in tokens if t in view.own_private_tasks}
    foreign = {t: view.foreign_public_offers[t] for t in tokens if t in view.foreign_public_offers}
    owners = view.original_owner_by_token
    if owners is not None:
        owners = ledger.canonical({t: owners[t] for t in tokens if t in owners})
    compact = replace(
        view, own_private_tasks=own, foreign_public_offers=foreign, original_owner_by_token=owners
    )
    return replace(request, view=compact)


def evaluate(pool, requests):
    original = tuple(requests)
    projected = tuple(project(r) for r in original)
    STATS["logical_requests"] += len(original)
    STATS["original_task_records"] += sum(
        len(r.view.own_private_tasks) + len(r.view.foreign_public_offers) for r in original
    )
    STATS["projected_task_records"] += sum(
        len(r.view.own_private_tasks) + len(r.view.foreign_public_offers) for r in projected
    )
    result = ORIGINAL_EVALUATE(pool, projected)
    assert len(result) == len(original)
    # Preserve the public evaluator API, including the caller's request object.
    return tuple(EvaluatedRouteBidRequest(request=r, bid=x.bid) for r, x in zip(original, result))


def install():
    scale.ScaleUnifiedRoutePool.evaluate = evaluate


def uninstall():
    scale.ScaleUnifiedRoutePool.evaluate = ORIGINAL_EVALUATE
