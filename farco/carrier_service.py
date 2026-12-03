"""Maintain local quotes and assemble compatible complete-route packages."""

from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations
import json
import math
from types import SimpleNamespace
import time
from farco import route_state as g
from farco import plan_checks
from farco.fixed_order_quote import local_requote
from farco.coordinator_client import normal_rows
from farco.route_quotation import CompleteRouteOracle, SECONDS_PER_START
from farco.kernels import package_conflicts as packages
from farco.kernels.atomic_route_bundle_master import (
    AtomicBundleSelectionResult,
    build_atomic_route_bundle,
    validate_atomic_bundle,
)
from farco.kernels.route_bidding_protocol import to_n_carrier_central_bids


class LocalFrozen(g.FrozenViews):
    def __init__(self, carrier, frozen):
        self.carrier = carrier
        source = frozen.scenario
        self.scenario = SimpleNamespace(
            private_tasks_by_carrier={carrier: dict(source.private_tasks_by_carrier[carrier])},
            public_offers_by_recipient={carrier: dict(source.public_offers_by_recipient[carrier])},
            depot_by_carrier={carrier: source.depot_by_carrier[carrier]},
            resource_limits_by_carrier={carrier: source.resource_limits_by_carrier[carrier]},
            protocol_config=source.protocol_config,
        )
        self.initial = {carrier: set(frozen.initial[carrier])}
        self.entry = {carrier: frozen.entry[carrier]}
        self.owners = dict(frozen.owners)  # IDs/ownership metadata, no foreign private geometry.
        self._tasks = {}

    def task(self, carrier, token):
        if carrier != self.carrier:
            raise PermissionError("cross-carrier private view denied")
        return super().task(carrier, token)

    def build(self, assignment):
        if set(assignment) != {self.carrier}:
            raise PermissionError("quote view must contain one carrier")
        return super().build(assignment)


class Carrier:
    def __init__(self, carrier, frozen, pool, replay=None, view_factory=LocalFrozen):
        self.carrier = carrier
        self.frozen = view_factory(carrier, frozen)
        self.scenario = self.frozen.scenario
        self.registry = {}
        self.references = {}
        self.requests = g.Requests(self.scenario, self.frozen)
        self.oracle = (
            None if replay is not None else CompleteRouteOracle(self.scenario, self.frozen, pool)
        )
        if self.oracle is not None:
            self.oracle.policy_arm = "V"
        self.replay = None if replay is None else list(replay)
        self.replay_index = 0
        self.quote_records = []
        self.counts = Counter()

    def store(self, bids):
        for bid in bids:
            assert bid.carrier == self.carrier
            assert set(bid.covered_tokens) == set(bid.planned_route_tokens)
            self.registry[bid.bid_id] = bid

    def activate(self, reference, ids):
        bids = [self.registry[i] for i in ids]
        orders = [list(map(str, b.planned_route_tokens)) for b in bids]
        orders.sort(key=lambda r: (len(r), tuple(r)))
        tokens = set(t for b in bids for t in b.covered_tokens)
        assert Counter(t for r in orders for t in r) == Counter(tokens)
        xy = {t: tuple(map(float, self.frozen.task(self.carrier, t).planning_xy)) for t in tokens}
        version = g.digest([orders, self.frozen.problem_key(self.carrier, tuple(sorted(tokens)))])
        self.references[reference] = SimpleNamespace(
            assignment={self.carrier: tokens},
            routes={self.carrier: orders},
            xy={self.carrier: xy},
            carrier_signatures={self.carrier: version},
        )
        return dict(
            tokens=sorted(t for t in tokens if self.frozen.owners[t] == self.carrier),
            assigned_tokens=sorted(tokens),
            version=version,
        )

    def handle(self, op, value):
        c = self.carrier
        if op == "activate":
            return self.activate(value["reference"], value["route_ids"])
        state = self.references["U"] if op != "quote" else self.references[value["reference"]]
        if op == "catalog":
            tokens = state.assignment[c]
            return dict(
                tokens=sorted(t for t in tokens if self.frozen.owners[t] == c),
                assigned_tokens=sorted(tokens),
                version=state.carrier_signatures[c],
            )
        if op == "shortlist":
            offers = self.scenario.public_offers_by_recipient[c]
            available = [t for t in value["tokens"] if t in offers]
            prices = {t: g.edge_proxy(c, t, state, self.scenario) for t in available}
            self.counts["single_edge_proxy_evaluations"] += len(available)
            chosen = sorted(
                (t for t in available if math.isfinite(prices[t])), key=lambda t: (prices[t], t)
            )[:8]
            return {"rows": [dict(token=t, proxy_m=float(prices[t])) for t in chosen]}
        if op == "cheap":
            selected = [row["token"] for row in value["rows"]]
            assert len(selected) <= 8 and len(selected) == len(set(selected))
            assert set(selected) <= {t for t in state.assignment[c] if self.frozen.owners[t] == c}
            prices = {row["token"]: row["proxy_m"] for row in value["rows"]}
            bundles = [(t,) for t in selected] + list(combinations(sorted(selected), 2))
            rows = []
            for tasks in bundles:
                tasks = tuple(sorted(tasks))
                removal = self.requests.removal(c, tasks, state)
                score = removal - sum(prices[t] for t in tasks)
                score -= len(tasks) * float(
                    self.scenario.protocol_config.disclosure_per_foreign_task_m
                )
                rows.append(dict(tokens=list(tasks), removal_m=removal, cheap_gain_m=score))
            return {"rows": rows}
        if op == "insert":
            tokens = tuple(value["tokens"])
            assert all(t in self.scenario.public_offers_by_recipient[c] for t in tokens)
            answer = g.native._best_insertion(
                contractor=c,
                tokens=tokens,
                routes=state.routes,
                xy=state.xy,
                scenario=self.scenario,
            )
            return dict(
                feasible=answer is not None,
                incremental_m=None if answer is None else float(answer[0]),
            )
        if op == "quote":
            tokens = tuple(value["tokens"])
            self.counts["complete_quotes"] += 1
            if self.replay is None:
                bids = self.oracle.quote(c, {c: set(tokens)}, state)
                record = None if not tokens else self.oracle.evidence[-1]
            elif not tokens:
                bids, record = (), None
            else:
                record = self.replay[self.replay_index]
                self.replay_index += 1
                assert record["carrier"] == c and tuple(record["tokens"]) == tokens
                assert record["problem_key"] == self.frozen.problem_key(c, tokens)
                assert record["current_seed_signature"] == state.carrier_signatures[c]
                bids = record["bids"]
            self.store(bids)
            if record is not None:
                self.quote_records.append(record)
            return dict(
                bids=normal_rows(to_n_carrier_central_bids(tuple(bids), self.frozen.owners)),
                problem_key=None if record is None else record["problem_key"],
                cold_cache_hit=False if record is None else record["cold_cache_hit"],
            )
        raise ValueError("unknown carrier operation")


class PrivateHost:
    """Trusted experiment assembly; this object never crosses to the coordinator."""

    def __init__(self, scenario, parent, pool, checkpoint, replay=None, carrier_factory=Carrier):
        self.scenario, self.parent, self.pool = scenario, parent, pool
        self.checkpoint = checkpoint
        self.frozen = g.FrozenViews(scenario, parent)
        self.owners = self.frozen.owners
        self.actors = {
            c: carrier_factory(
                c,
                self.frozen,
                pool,
                None
                if replay is None
                else [r for r in replay["evidence"]["quote_evidence"] if r["carrier"] == c],
            )
            for c in sorted(self.frozen.initial)
        }
        self.raw = packages._with_persisted_owner_fallback(parent, task_owner_by_token=self.owners)
        self.protected, self.price_rows = self.normalize()
        self.current = self.protected
        self.u_plan = None
        self.packages, self.steps, self.quote_order = [], [], []
        self.previous_package_count = 0
        for c, actor in self.actors.items():
            actor.store([b for b in self.protected.submitted_bids if b.carrier == c])
            ids = [i for i in self.protected.selected_bid_ids if i in actor.registry]
            actor.activate("entry", ids)
        self.checkpoint("view_entry", self.protected, 0)

    def normalize(self):
        requote = local_requote
        bids, rows = [], []
        for bid in self.raw.submitted_bids:
            actor = self.actors[str(bid.carrier)]
            tokens = tuple(sorted(bid.covered_tokens))
            view = actor.frozen.build({actor.carrier: set(tokens)})[actor.carrier]
            key = actor.frozen.problem_key(actor.carrier, tokens)
            fresh = requote(bid, view, self.scenario.protocol_config, key)
            bids.append(fresh)
            rows.append(
                dict(
                    old_id=bid.bid_id,
                    new_id=fresh.bid_id,
                    carrier=actor.carrier,
                    view_key=key,
                    old_cost=float(bid.quoted_cost_m),
                    new_cost=float(fresh.quoted_cost_m),
                    difference=float(fresh.quoted_cost_m - bid.quoted_cost_m),
                    same_order=True,
                    same_coverage=True,
                    new_route_searches=0,
                )
            )
        rank = {
            str(b.bid_id): i
            for i, b in enumerate(sorted(self.raw.submitted_bids, key=lambda b: str(b.bid_id)))
        }
        mapping = {
            r[
                "new_id"
            ]: f"r62_view_{rank[r['old_id']]:08d}_{g.digest([r['old_id'], r['view_key']])[:24]}"
            for r in rows
        }
        bids = tuple(replace(b, bid_id=mapping[b.bid_id]) for b in bids)
        old_to_new = {r["old_id"]: mapping[r["new_id"]] for r in rows}
        rows = [dict(r, new_id=mapping[r["new_id"]]) for r in rows]
        by_id = {b.bid_id: b for b in bids}
        selected = tuple(old_to_new[i] for i in self.parent.selected_bid_ids)
        fallback = tuple(old_to_new[i] for i in self.raw.own_only_fallback_bid_ids)
        selection = AtomicBundleSelectionResult(
            selected,
            (),
            sum(by_id[i].quoted_cost_m for i in selected),
            "fixed_entry_routes_revalued_no_optimization",
            False,
            False,
            None,
            0.0,
            len(bids),
            "r62_full_entry_view",
            "feasible_fixed_entry",
        )
        fallback_bids = tuple(by_id[i] for i in fallback)
        result = replace(
            self.raw,
            submitted_bids=bids,
            central_bids=to_n_carrier_central_bids(bids, self.owners),
            selected_bid_ids=selected,
            selection=selection,
            own_only_fallback_bid_ids=fallback,
            own_only_fallback_submitted_bids=fallback_bids,
            own_only_fallback_central_bids=to_n_carrier_central_bids(fallback_bids, self.owners),
        )
        return result, rows

    def handle(self, carrier, operation, payload):
        if carrier != "_assembler":
            if carrier not in self.actors:
                raise PermissionError("unknown carrier")
            actor = self.actors[carrier]
            answer = actor.handle(operation, payload)
            if operation == "quote" and payload["tokens"]:
                self.quote_order.append(actor.quote_records[-1])
            return answer
        if operation == "register_bundle":
            all_bids = {k: v for actor in self.actors.values() for k, v in actor.registry.items()}
            components = tuple(all_bids[i] for i in payload["route_ids"])
            package = build_atomic_route_bundle(payload["summary"]["bundle_id"], components)
            assert json.loads(json.dumps(asdict(package.central))) == payload["summary"]
            validate_atomic_bundle(
                package,
                all_task_tokens=self.parent.all_task_tokens,
                resource_limits=self.parent.carrier_resource_limits,
            )
            self.packages.append(package)
            return {"ok": True}
        if operation == "checkpoint":
            values = dict(payload["selection"])
            for field in ("selected_route_bid_ids", "selected_bundle_ids"):
                values[field] = tuple(values[field])
            selection = AtomicBundleSelectionResult(**values)
            candidate = packages._materialize_selection(
                self.protected, self.packages, selection, task_owner_by_token=self.owners
            )
            before = self.current
            expected_fallback = (
                candidate.selection.objective_value > before.selection.objective_value + 1e-8
            )
            assert payload["fallback"] == expected_fallback
            if not expected_fallback:
                self.current = candidate
            assert list(self.current.selected_bid_ids) == payload["selected_ids"]
            assert abs(self.current.selection.objective_value - payload["objective_value"]) < 1e-7
            plan_checks.check_plan(self.current, {"owners": self.owners})
            added = tuple(self.packages[self.previous_package_count :])
            self.previous_package_count = len(self.packages)
            step = dict(
                phase=payload["phase"],
                before=before,
                after=self.current,
                packages=added,
                selection=selection,
                fallback=expected_fallback,
            )
            if payload["phase"] == "U":
                self.u_plan = self.current
            else:
                step.update(
                    request_parent=self.u_plan,
                    nominations=payload["nominations"],
                    proposals=payload["proposals"],
                    audit=payload["audit"],
                )
            self.steps.append(step)
            self.checkpoint(payload["phase"], self.current, len(self.packages))
            return {"ok": True}
        raise PermissionError("assembler accepts only package IDs and selection records")

    def initial_message(self, deadline):
        return dict(
            normal=normal_rows(self.protected.central_bids),
            all_task_tokens=list(self.protected.all_task_tokens),
            resource_limits={
                c: r.max_couriers for c, r in self.protected.carrier_resource_limits.items()
            },
            fallback_ids=list(self.protected.own_only_fallback_bid_ids),
            selected_ids=list(self.protected.selected_bid_ids),
            objective_value=self.protected.selection.objective_value,
            deadline=deadline,
            capacity=self.scenario.protocol_config.max_tasks_per_route,
        )

    def finish(self, coordination, started, preparation):
        if any(a.replay is not None for a in self.actors.values()):
            assert all(a.replay_index == len(a.replay) for a in self.actors.values())
        evidence = dict(
            protected=self.protected,
            entry_assignment=self.frozen.initial,
            steps=self.steps,
            packages=self.packages,
            quote_evidence=self.quote_order,
            R62_full_view_version=dict(
                original_expanded=self.raw,
                normalized_entry=self.protected,
                price_rows=self.price_rows,
                scope_restricted=False,
                owner_fallback_preserved=True,
                original_column_order_preserved=True,
            ),
            R80_policy=dict(
                arm="V",
                cap=SECONDS_PER_START,
                original_FullOracle_code_reused=True,
                original_requests_class_unchanged=False,
                original_request_rules_preserved=True,
                original_fleet_and_fees_unchanged=True,
                prefix_unchanged=True,
                U_unchanged=False,
                menus_may_change_from_new_U_routes=True,
            ),
        )
        counts = Counter(coordination["central_request_counts"])
        for actor in self.actors.values():
            counts.update({k: v for k, v in actor.counts.items() if k != "complete_quotes"})
            counts.update(actor.requests.counts)
        trace = [t for q in self.quote_order for t in q["pricing_trace"]]
        fresh = [t for t in trace if not t["chain_cache_hit"]]
        logical = sum(a.counts["complete_quotes"] for a in self.actors.values())
        cold_keys = {q["problem_key"] for q in self.quote_order if not q["cold_cache_hit"]}
        duration = time.perf_counter() - started
        stats = dict(
            arm="G",
            suffix_wall_sec=duration,
            soft_limit_reached=coordination["soft_limit_reached"],
            soft_limit_overrun_sec=max(0.0, duration - 60.0),
            initial_carriers_quoted=coordination["initial_carriers_quoted"],
            transfer_proposals_quoted=coordination["transfer_proposals_quoted"],
            complete_carrier_quote_calls=logical,
            unique_cold_carrier_quotes=len(cold_keys),
            suffix_logical_route_evaluations=sum(
                a.oracle.jobs for a in self.actors.values() if a.oracle is not None
            ),
            request_counts=dict(counts),
            selected_package_count=len(self.current.selection.selected_bundle_ids),
            completed_batches=coordination["completed_batches"],
            generated_atomic_packages=len(self.packages),
            control_id="R108_summary_interface",
            view_preparation_wall_sec=preparation,
            suffix_soft_budget_total_sec=60.0,
            normal_columns_original=len(self.raw.central_bids),
            normal_columns_revalued=len(self.protected.central_bids),
            route_cost_revaluations=len(self.price_rows),
            route_prices_changed=sum(abs(r["difference"]) > 1e-6 for r in self.price_rows),
            route_searches_during_revaluation=0,
            task_scope_restricted=False,
            original_requests_class_unchanged=False,
            original_request_rules_preserved=True,
            R80_arm="V",
            uniform_chain_cap_sec=SECONDS_PER_START,
            new_sequence_chains=len(fresh),
            sequence_accepted_moves=sum(t["proof"]["stats"]["accepted"] for t in fresh),
            sequence_local_optima=sum(
                t["proof"]["stats"]["stop"] == "local_optimum" for t in fresh
            ),
            max_chain_cap_overrun_sec=max(
                (t["proof"]["cap_overrun_sec"] for t in fresh), default=0.0
            ),
            online_C_calibration_calls=0,
            central_state_keys=coordination["central_state_keys"],
        )
        return self.current, evidence, stats
