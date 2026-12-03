"""Immutable canonical owner maps: validate once, reuse without repeated sort."""

import sys
import os
from pathlib import Path
from dataclasses import replace
from farco.kernels import delegation_semantics as semantics
from farco.kernels import adapted_baselines as adapted
from farco.kernels import multi_manager_contract_net as multi
from farco.kernels import quote_workers as engine
from farco.kernels import multiroute_search as quality

ORIGINAL_CANONICAL = semantics.canonical_owner_map
ORIGINAL_OWNER_BY_TOKEN = adapted._owner_by_token
ORIGINAL_OWNER_MAP = multi._owner_map
ORIGINAL_ASSIGNMENT_VIEWS = adapted._assignment_views
ORIGINAL_COMPACT = quality._compact_chain_worker_view
ORIGINAL_INITIALIZER = engine._initialize_worker
FORMAL = Path(semantics.__file__).resolve().parent
FORMAL_PREFIX = str(FORMAL).replace("\\", "/").casefold().removeprefix("//?/") + "/"
CHANGES = []


class FrozenOwnerMap(dict):
    __slots__ = ("_sealed",)

    def __init__(self, values=()):
        if getattr(self, "_sealed", False):
            raise TypeError("original owners are immutable")
        values = values if hasattr(values, "items") else dict(values)
        dict.__init__(self, ORIGINAL_CANONICAL(values))
        self._sealed = True

    def _deny(self, *args, **kwargs):
        raise TypeError("original owners are immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _deny

    def __reduce__(self):
        return (FrozenOwnerMap, (dict(self),))


def canonical(owner_by_token):
    if isinstance(owner_by_token, FrozenOwnerMap):
        return owner_by_token
    return FrozenOwnerMap(owner_by_token)


def owner_by_token(scenario):
    return canonical(ORIGINAL_OWNER_BY_TOKEN(scenario))


def owner_map(scenario):
    return canonical(ORIGINAL_OWNER_MAP(scenario))


def assignment_views(scenario, assignment):
    views = ORIGINAL_ASSIGNMENT_VIEWS(scenario, assignment)
    return {
        c: replace(v, original_owner_by_token=canonical(v.original_owner_by_token))
        for c, v in views.items()
    }


def compact(view, tokens):
    result = ORIGINAL_COMPACT(view, tokens)
    return replace(result, original_owner_by_token=canonical(result.original_owner_by_token))


def initialize_worker():
    ORIGINAL_INITIALIZER()
    install()
    from farco import insertion_cache as lazy_insertion

    lazy_insertion.install()


def install():
    replacements = {
        ORIGINAL_CANONICAL: canonical,
        ORIGINAL_OWNER_BY_TOKEN: owner_by_token,
        ORIGINAL_OWNER_MAP: owner_map,
        ORIGINAL_COMPACT: compact,
        ORIGINAL_ASSIGNMENT_VIEWS: assignment_views,
    }
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path:
            continue
        # Module origins are trusted import-loader paths from the pinned source.
        # No filesystem resolution is needed for each third-party module.
        try:
            inside = (
                os.path.abspath(path)
                .replace("\\", "/")
                .casefold()
                .removeprefix("//?/")
                .startswith(FORMAL_PREFIX)
            )
        except (OSError, ValueError, TypeError):
            inside = False
        if not inside:
            continue
        for name, value in list(vars(module).items()):
            # Identity checks avoid hashing arbitrary module attributes.
            for original, replacement in replacements.items():
                if value is original:
                    CHANGES.append((module, name, original))
                    setattr(module, name, replacement)
                    break


def uninstall():
    while CHANGES:
        module, name, original = CHANGES.pop()
        setattr(module, name, original)
