"""Account for task ownership and delegation costs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from hashlib import sha256
import json

DELEGATION_COST_PER_FOREIGN_TASK_M = 28.0


def canonical_owner_map(owner_by_token: Mapping[str, object]) -> dict[str, str]:
    """Return a normalized copy; callers must treat it as immutable."""

    result = {str(token): str(owner) for token, owner in owner_by_token.items()}
    if len(result) != len(owner_by_token):
        raise ValueError("duplicate task token in original-owner map")
    if any(not token or not owner for token, owner in result.items()):
        raise ValueError("original-owner map contains an empty token or owner")
    return dict(sorted(result.items()))


def original_owner_hash(owner_by_token: Mapping[str, object]) -> str:
    payload = json.dumps(
        canonical_owner_map(owner_by_token),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def delegation_cost_delta_for_transfer(
    task_tokens: Iterable[str],
    current_executor: str,
    new_executor: str,
    original_owner_by_token: Mapping[str, object],
    *,
    per_foreign_task_m: float = DELEGATION_COST_PER_FOREIGN_TASK_M,
) -> float:
    """Return the delegation-cost change caused by a transfer.

    Positive values mean the candidate becomes more expensive; negative values
    mean a task is returned to its original owner.
    """

    owners = canonical_owner_map(original_owner_by_token)
    tokens = tuple(map(str, task_tokens))
    if len(tokens) != len(set(tokens)):
        raise ValueError("transfer tokens must be unique")
    if any(token not in owners for token in tokens):
        raise ValueError("transfer contains an unknown task token")
    delta = sum(
        (int(str(new_executor) != owners[token]) - int(str(current_executor) != owners[token]))
        for token in tokens
    )
    return float(delta * float(per_foreign_task_m))


def expected_delegation_cost_for_bid(
    task_tokens: Iterable[str],
    executor: str,
    original_owner_by_token: Mapping[str, object],
    *,
    per_foreign_task_m: float = DELEGATION_COST_PER_FOREIGN_TASK_M,
) -> float:
    """Return the delegation component expected for one route bid."""

    owners = canonical_owner_map(original_owner_by_token)
    tokens = tuple(map(str, task_tokens))
    if len(tokens) != len(set(tokens)):
        raise ValueError("route-bid tokens must be unique")
    if any(token not in owners for token in tokens):
        raise ValueError("route bid contains an unknown task token")
    count = sum(1 for token in tokens if str(executor) != owners[token])
    return float(count * float(per_foreign_task_m))


def assert_owner_map_unchanged(before: Mapping[str, object], after: Mapping[str, object]) -> None:
    """Fail fast if any planning stage mutates original ownership."""

    if canonical_owner_map(before) != canonical_owner_map(after):
        raise AssertionError("original_owner_by_token changed during planning")
