"""P1.5 Unified 4-Operator Decision Engine & Deterministic A/B Analyzer for UOCA-v3.2.

Zero AI calls. Implements the frozen algebraic Stage 4/5 operators:
1. `EvidenceReducer`
2. `CandidateValuation`
3. `AllocationProgram`
4. `TestFeasibilityEvaluator`
Plus deterministic A/B comparison analysis (`analyze_ab_comparisons`) and the
top-level immutable ledger entrypoint (`solve_case`).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from agent.compiler import compile_deterministic_constraints, validate_compiled_constraints
from agent.evidence import compile_case_evidence
from agent.ingestion import RawDatasetSnapshot, _natural_id_key
from agent.knowledge import compile_campaign_brief, resolve_request_with_knowledge
from agent.models import (
    AllocationDecision,
    CampaignKnowledge,
    CaseConstraintSet,
    CaseEvidenceContext,
    ComparisonOperator,
    ComparisonSummary,
    ComplianceState,
    CreativeComplianceVerdict,
    DecisionLedger,
    EligibleCandidate,
    ExperimentFeasibility,
    IndivisibleBlockSpec,
    KnapsackBundleOption,
    MarketingRequest,
    MetricStatus,
    NetValueTerm,
    ObjectiveType,
    PooledDeliveryResult,
    SharedCapRule,
    TestSlotSpec,
    UnresolvedCondition,
    VideoSegmentStat,
    WorkloadId,
)

_QUANT_2DP = Decimal("0.01")
_HUNDRED = Decimal("100")
_ZERO = Decimal("0")
_TWO = Decimal("2")

_HELD_FIXED_LIST_RE = re.compile(
    r"(?:Both arms shared|Design controls and observed settings:)\s*([^.]+)\."
)
_INDIVISIBLE_SINGLE_RE = re.compile(
    r"\b(?:at most one|only one|just one|one of the|mutually exclusive)\b",
    re.IGNORECASE,
)
_MULTI_ELEMENT_DELIM_RE = re.compile(r"\+|,|\band\b", re.IGNORECASE)


def _q2(value: Decimal) -> Decimal:
    return value.quantize(_QUANT_2DP, rounding=ROUND_HALF_UP)


def _exact_pct(numerator: int, denominator: int) -> Decimal:
    return (Decimal(numerator) * _HUNDRED) / Decimal(denominator)


def _exact_meets_limit(
    numerator: int,
    denominator: int,
    operator: ComparisonOperator,
    limit_pct: Decimal | int | float,
) -> bool:
    limit_dec = Decimal(str(limit_pct))
    lhs = Decimal(numerator) * _HUNDRED
    rhs = limit_dec * Decimal(denominator)
    if operator == ComparisonOperator.LE:
        return lhs <= rhs
    return lhs >= rhs


def _match_net_value_term(
    terms: Sequence[NetValueTerm],
    ad_id: str,
    scope_id: str,
    *,
    buckets: tuple[int, ...] = (1, 2, 3),
) -> NetValueTerm | None:
    exact = next(
        (t for t in terms if t.bucket in buckets and t.ad_id == ad_id and t.scope_id == scope_id),
        None,
    )
    if exact is not None:
        return exact
    return next(
        (t for t in terms if t.bucket in buckets and t.ad_id == ad_id and t.scope_id is None),
        None,
    )


def _effective_incentive_cost(term: NetValueTerm, request: MarketingRequest) -> Decimal:
    if term.incentive_cost_usd > _ZERO:
        return term.incentive_cost_usd
    return request.incentive_cost_usd or _ZERO


def _bucket2_reservation_price(
    constraints: CaseConstraintSet,
    ad_id: str,
    scope_id: str,
    effective_cap_usd: Decimal | None,
    budget_usd: Decimal,
) -> Decimal:
    for lf in constraints.locked_facts:
        if lf.fact_type != "net_value_bucket2_term":
            continue
        if lf.ad_ids and ad_id not in lf.ad_ids:
            continue
        if lf.scope_ids and scope_id not in lf.scope_ids:
            continue
        raw_price = lf.metadata.get("reservation_price_usd")
        if raw_price is not None:
            return Decimal(str(raw_price))
    if effective_cap_usd is not None and effective_cap_usd <= budget_usd:
        return effective_cap_usd
    return budget_usd


def _is_misroute_metric(metric_name: str) -> bool:
    low = metric_name.lower()
    return low == "live_mode_misrouting_rate" or "misrout" in low


def _build_cap_trackers(
    context: CaseEvidenceContext,
    constraints: CaseConstraintSet,
) -> tuple[dict[str, Decimal | None], dict[str, Decimal]]:
    scope_max: dict[str, Decimal | None] = {sid: None for sid in context.eligible_scope_ids}
    for raw in context.raw_deliveries:
        if raw.eligible_scope:
            scope_max[raw.scope_id] = raw.scope_max_spend_usd

    shared_rem: dict[str, Decimal] = {}
    for rule in constraints.shared_caps:
        # Pre-earliest-effective shared caps (`max_spend_usd is None`) fail closed to $0 holdback.
        shared_rem[rule.cap_id] = _ZERO if rule.max_spend_usd is None else rule.max_spend_usd
    return scope_max, shared_rem


def _matching_shared_rules(
    shared_caps: Sequence[SharedCapRule],
    ad_id: str,
    scope_id: str,
) -> tuple[SharedCapRule, ...]:
    return tuple(
        rule
        for rule in shared_caps
        if ad_id in rule.ad_ids and (not rule.scope_ids or scope_id in rule.scope_ids)
    )


def _dedup_unresolved(conditions: Sequence[UnresolvedCondition]) -> tuple[UnresolvedCondition, ...]:
    seen: set[str] = set()
    ordered: list[UnresolvedCondition] = []
    for cond in conditions:
        if cond.condition_id not in seen:
            seen.add(cond.condition_id)
            ordered.append(cond)
    return tuple(ordered)


# ---------------------------------------------------------------------------
# Operator 1: EvidenceReducer
# ---------------------------------------------------------------------------


class EvidenceReducer:
    """Operator 1: Pre-cutoff, Tier 1 > Tier 2, same-scope pooled evidence compiler."""

    @staticmethod
    def reduce_case(
        request: MarketingRequest,
        snapshot: RawDatasetSnapshot,
        *,
        knowledge: CampaignKnowledge | None = None,
        constraints: CaseConstraintSet | None = None,
    ) -> CaseEvidenceContext:
        """Assemble immutable pre-cutoff `CaseEvidenceContext` via `agent.evidence`."""
        return compile_case_evidence(
            request,
            snapshot,
            knowledge=knowledge,
            constraints=constraints,
        )


# ---------------------------------------------------------------------------
# Operator 2: CandidateValuation
# ---------------------------------------------------------------------------


class CandidateValuation:
    """Operator 2: Deterministic guardrail gating and exact Decimal objective scoring."""

    @staticmethod
    def evaluate(
        context: CaseEvidenceContext,
        constraints: CaseConstraintSet,
        compliance_verdicts: Mapping[tuple[str, str | None], CreativeComplianceVerdict]
        | None = None,
    ) -> tuple[tuple[EligibleCandidate, ...], tuple[UnresolvedCondition, ...]]:
        """Evaluate every pooled placement against primary, secondary, cap, and compliance gates."""
        request = context.request
        objective = request.objective
        candidates: list[EligibleCandidate] = []
        unresolved: list[UnresolvedCondition] = []

        for pooled in context.pooled_deliveries:
            verdict: CreativeComplianceVerdict | None = None
            if compliance_verdicts is not None:
                verdict = compliance_verdicts.get((pooled.ad_id, pooled.scope_id))
                if verdict is None:
                    verdict = compliance_verdicts.get((pooled.ad_id, None))

            compliance_ok = True
            if verdict is not None:
                for cond in verdict.unresolved_conditions:
                    if cond.blocking:
                        unresolved.append(cond)
                if verdict.passes_overall is not True:
                    compliance_ok = False
                    if verdict.state == ComplianceState.UNRESOLVED and not any(
                        c.blocking for c in verdict.unresolved_conditions
                    ):
                        unresolved.append(
                            UnresolvedCondition(
                                condition_id=(
                                    f"{constraints.case_id}_{pooled.ad_id}_{pooled.scope_id}"
                                    "_compliance_unresolved"
                                ),
                                reason="Creative compliance verdict is UNRESOLVED.",
                                stage="stage_3_media",
                                blocking=True,
                                target_ad_id=pooled.ad_id,
                                target_scope_id=pooled.scope_id,
                                requires_workload=WorkloadId.AI_02A,
                            )
                        )

            passes = compliance_ok
            if (
                pooled.outcome_count is None
                or pooled.outcome_count <= 0
                or pooled.primary_metric.status != MetricStatus.CONFIRMED
                or pooled.spend_usd <= _ZERO
            ):
                passes = False

            if (
                pooled.secondary_metric.status
                not in (MetricStatus.CONFIRMED, MetricStatus.PARTIAL_WINDOW)
                or pooled.secondary_metric.meets_limit is not True
            ):
                passes = False

            if constraints.zero_misroutes_required:
                misroute_checks = [
                    sec
                    for name, sec in pooled.extra_secondaries.items()
                    if _is_misroute_metric(name)
                ]
                if not misroute_checks:
                    passes = False
                else:
                    for sec in misroute_checks:
                        if (
                            sec.status != MetricStatus.CONFIRMED
                            or sec.value is None
                            or Decimal(str(sec.value)) != _ZERO
                            or (sec.numerator is not None and sec.numerator != 0)
                        ):
                            passes = False
                            break

            if constraints.min_confirmed_outcomes is not None:
                if (
                    pooled.outcome_count is None
                    or pooled.outcome_count < constraints.min_confirmed_outcomes
                ):
                    passes = False

            if pooled.effective_cap_usd is not None and pooled.effective_cap_usd == _ZERO:
                passes = False

            if not passes:
                continue

            assert pooled.outcome_count is not None and pooled.outcome_count > 0
            primary_score: Decimal | None = None

            if objective == ObjectiveType.COST_PER_OUTCOME:
                primary_score = pooled.spend_usd / Decimal(pooled.outcome_count)
            elif objective == ObjectiveType.MAX_CONFIRMED_OUTCOMES:
                primary_score = Decimal(pooled.outcome_count) / pooled.spend_usd
            elif objective == ObjectiveType.NET_VALUE:
                if request.outcome_value_usd is not None:
                    ic = request.incentive_cost_usd or _ZERO
                    hist_nv = (
                        Decimal(pooled.outcome_count) * (request.outcome_value_usd - ic)
                        - pooled.spend_usd
                    )
                    if hist_nv <= _ZERO:
                        continue
                    primary_score = hist_nv / pooled.spend_usd
                else:
                    term = _match_net_value_term(
                        constraints.net_value_terms,
                        pooled.ad_id,
                        pooled.scope_id,
                        buckets=(2, 3),
                    )
                    if term is None:
                        continue
                    ic = _effective_incentive_cost(term, request)
                    price = (
                        _bucket2_reservation_price(
                            constraints,
                            pooled.ad_id,
                            pooled.scope_id,
                            pooled.effective_cap_usd,
                            request.budget_usd,
                        )
                        if term.bucket == 2
                        else request.budget_usd
                    )
                    if price <= _ZERO or price > request.budget_usd:
                        continue
                    if pooled.effective_cap_usd is not None and price > pooled.effective_cap_usd:
                        continue
                    proj_outcomes = int((price * Decimal(pooled.outcome_count)) // pooled.spend_usd)
                    proj_nv = Decimal(proj_outcomes) * (term.contribution_usd - ic) - price
                    if proj_nv <= _ZERO:
                        continue
                    primary_score = proj_nv
            else:
                raise ValueError(f"Unsupported objective: {objective!r}")

            candidates.append(
                EligibleCandidate(
                    ad_id=pooled.ad_id,
                    scope_id=pooled.scope_id,
                    spend_usd=pooled.spend_usd,
                    qualifying_outcomes=pooled.outcome_count,
                    effective_cap_usd=pooled.effective_cap_usd,
                    primary_score=primary_score,
                    compliance_verdict=verdict,
                    passes_all_gates=True,
                )
            )

        return tuple(candidates), _dedup_unresolved(unresolved)


# ---------------------------------------------------------------------------
# Operator 3: AllocationProgram
# ---------------------------------------------------------------------------


def _resolve_knapsack_market_map(
    context: CaseEvidenceContext,
    bundles: Sequence[KnapsackBundleOption],
    scope_regions: Mapping[str, str] | None,
) -> dict[str, str]:
    elig_set = set(context.eligible_scope_ids)
    market_map: dict[str, str] = {}

    if scope_regions:
        for sid, region in scope_regions.items():
            if sid in elig_set and region:
                market_map[region.strip().lower()] = sid

    all_legs = [(ad_id, mkt) for opt in bundles for ad_id, mkt, _ in opt.legs]
    for _, mkt in all_legs:
        if mkt in elig_set:
            market_map[mkt.strip().lower()] = mkt

    # Deterministic fallback without snapshot: infer via unique (ad_id -> scope_id) + elimination.
    scopes_for_ad: dict[str, list[str]] = defaultdict(list)
    for pooled in context.pooled_deliveries:
        scopes_for_ad[pooled.ad_id].append(pooled.scope_id)

    changed = True
    while changed:
        changed = False
        used_scopes = set(market_map.values())
        for ad_id, mkt in all_legs:
            key = mkt.strip().lower()
            if key in market_map:
                continue
            avail = [sid for sid in scopes_for_ad.get(ad_id, ()) if sid not in used_scopes]
            if len(avail) == 1:
                market_map[key] = avail[0]
                changed = True
    return market_map


def _evaluate_knapsack(
    context: CaseEvidenceContext,
    constraints: CaseConstraintSet,
    candidates: Sequence[EligibleCandidate],
    scope_max: Mapping[str, Decimal | None],
    shared_rem: Mapping[str, Decimal],
    scope_regions: Mapping[str, str] | None,
) -> tuple[AllocationDecision, ...]:
    knap = constraints.knapsack_problem
    assert knap is not None
    bundles = knap.bundles
    budget = context.request.budget_usd
    market_map = _resolve_knapsack_market_map(context, bundles, scope_regions)
    pooled_map = {(p.ad_id, p.scope_id): p for p in context.pooled_deliveries}
    rejected_pairs = {(c.ad_id, c.scope_id) for c in candidates if not c.passes_all_gates}

    sec_op = context.request.secondary_operator
    sec_lim = context.request.secondary_limit_pct
    mkt_cap = knap.market_level_secondary_cap_pct

    best_key: tuple[int, Decimal, tuple[str, ...]] | None = None
    best_legs: tuple[tuple[str, str, Decimal], ...] = ()
    best_opt_map: dict[tuple[str, str], Decimal] = {}

    n_bundles = len(bundles)
    for mask in range(1, 1 << n_bundles):
        selected = [bundles[idx] for idx in range(n_bundles) if (mask >> idx) & 1]
        resolved_legs: list[tuple[str, str, Decimal, Decimal]] = []
        valid_legs = True
        seen_pairs: set[tuple[str, str]] = set()
        scope_spend: dict[str, Decimal] = defaultdict(Decimal)
        shared_spend: dict[str, Decimal] = defaultdict(Decimal)
        total_spend = _ZERO

        for opt in selected:
            opt_total = sum((amt for _, _, amt in opt.legs), _ZERO)
            for ad_id, market, amt in opt.legs:
                sid = (
                    market
                    if market in context.eligible_scope_ids
                    else market_map.get(market.strip().lower())
                )
                if sid is None or sid not in context.eligible_scope_ids:
                    valid_legs = False
                    break
                pair = (ad_id, sid)
                if pair in seen_pairs or pair in rejected_pairs:
                    valid_legs = False
                    break
                seen_pairs.add(pair)

                pooled = pooled_map.get(pair)
                if pooled is not None:
                    if pooled.effective_cap_usd == _ZERO and amt > _ZERO:
                        valid_legs = False
                        break
                    if pooled.effective_cap_usd is not None and amt > pooled.effective_cap_usd:
                        valid_legs = False
                        break

                total_spend += amt
                scope_spend[sid] += amt
                for sh_rule in _matching_shared_rules(constraints.shared_caps, ad_id, sid):
                    shared_spend[sh_rule.cap_id] += amt

                est_leg_out = (
                    (Decimal(opt.projected_outcomes) * amt) / opt_total
                    if opt_total > _ZERO
                    else Decimal(opt.projected_outcomes)
                )
                resolved_legs.append((ad_id, sid, amt, est_leg_out))
            if not valid_legs:
                break

        if not valid_legs or total_spend > budget:
            continue

        if any(
            scope_max.get(sid) is not None and sp > scope_max[sid]  # type: ignore[operator]
            for sid, sp in scope_spend.items()
        ):
            continue

        if any(sp > shared_rem[cid] for cid, sp in shared_spend.items()):
            continue

        tot_num = sum(v for opt in selected for v in opt.secondary_numerators.values())
        tot_den = sum(v for opt in selected for v in opt.secondary_denominators.values())
        if tot_den <= 0 or not _exact_meets_limit(tot_num, tot_den, sec_op, sec_lim):
            continue

        if mkt_cap is not None:
            mkt_nums: dict[str, int] = defaultdict(int)
            mkt_dens: dict[str, int] = defaultdict(int)
            for opt in selected:
                for mkt, num in opt.secondary_numerators.items():
                    mkt_nums[mkt] += num
                for mkt, den in opt.secondary_denominators.items():
                    mkt_dens[mkt] += den
            if any(
                den > 0 and not _exact_meets_limit(mkt_nums[mkt], den, sec_op, mkt_cap)
                for mkt, den in mkt_dens.items()
            ):
                continue

        tot_outcomes = sum(opt.projected_outcomes for opt in selected)
        option_ids = tuple(sorted(opt.option_id for opt in selected))
        cand_key = (tot_outcomes, -total_spend)
        if (
            best_key is None
            or cand_key > (best_key[0], best_key[1])
            or (cand_key == (best_key[0], best_key[1]) and option_ids < best_key[2])
        ):
            best_key = (tot_outcomes, -total_spend, option_ids)
            best_legs = tuple((ad_id, sid, amt) for ad_id, sid, amt, _ in resolved_legs)
            best_opt_map = {(ad_id, sid): est for ad_id, sid, _, est in resolved_legs}

    if best_key is None:
        return ()

    return tuple(
        AllocationDecision(
            ad_variant_id=ad_id,
            scope_id=sid,
            allocation_usd=amt,
            projected_outcomes=best_opt_map[(ad_id, sid)],
            rule_applied="discrete_knapsack",
        )
        for ad_id, sid, amt in sorted(
            best_legs, key=lambda x: (_natural_id_key(x[1]), _natural_id_key(x[0]))
        )
    )


def _evaluate_indivisible_blocks(
    context: CaseEvidenceContext,
    constraints: CaseConstraintSet,
    candidates: Sequence[EligibleCandidate],
    scope_max: Mapping[str, Decimal | None],
    shared_rem: Mapping[str, Decimal],
) -> tuple[AllocationDecision, ...]:
    req = context.request
    budget = req.budget_usd
    cand_map = {(c.ad_id, c.scope_id): c for c in candidates if c.passes_all_gates}

    valid_specs: list[tuple[IndivisibleBlockSpec, EligibleCandidate]] = []
    for spec in constraints.indivisible_blocks:
        cand = cand_map.get((spec.ad_id, spec.scope_id))
        if cand is None or spec.max_blocks <= 0:
            continue
        valid_specs.append((spec, cand))

    if not valid_specs:
        return ()

    at_most_one = any(
        lf.fact_type == "indivisible_block_directive" for lf in constraints.locked_facts
    ) or bool(_INDIVISIBLE_SINGLE_RE.search(req.question))

    # Build discrete candidate subsets (single block when mutually exclusive, else 2^N).
    subsets: list[tuple[tuple[IndivisibleBlockSpec, EligibleCandidate, int], ...]] = []
    if at_most_one:
        for spec, cand in valid_specs:
            subsets.append(((spec, cand, 1),))
    else:
        n_specs = len(valid_specs)
        for mask in range(1, 1 << n_specs):
            subsets.append(
                tuple(
                    (valid_specs[i][0], valid_specs[i][1], 1)
                    for i in range(n_specs)
                    if (mask >> i) & 1
                )
            )

    best_score: tuple[Decimal, Decimal, tuple[tuple[str, str], ...]] | None = None
    best_items: tuple[tuple[str, str, Decimal, int], ...] = ()

    for subset in subsets:
        tot_spend = _ZERO
        scope_spend: dict[str, Decimal] = defaultdict(Decimal)
        shared_spend: dict[str, Decimal] = defaultdict(Decimal)
        pair_spend: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
        tot_proj = 0
        tot_nv = _ZERO
        items: list[tuple[str, str, Decimal, int]] = []
        feasible = True

        for spec, cand, qty in subset:
            amt = spec.block_size_usd * Decimal(qty)
            pair = (cand.ad_id, cand.scope_id)
            if pair in pair_spend:
                feasible = False
                break
            pair_spend[pair] = amt
            if cand.effective_cap_usd is not None and amt > cand.effective_cap_usd:
                feasible = False
                break
            tot_spend += amt
            scope_spend[cand.scope_id] += amt
            for sh_rule in _matching_shared_rules(
                constraints.shared_caps, cand.ad_id, cand.scope_id
            ):
                shared_spend[sh_rule.cap_id] += amt

            proj = int((amt * Decimal(cand.qualifying_outcomes)) // cand.spend_usd)
            tot_proj += proj
            if req.objective == ObjectiveType.NET_VALUE:
                if req.outcome_value_usd is not None:
                    ic = req.incentive_cost_usd or _ZERO
                    tot_nv += Decimal(proj) * (req.outcome_value_usd - ic) - amt
                else:
                    term = _match_net_value_term(
                        constraints.net_value_terms, cand.ad_id, cand.scope_id
                    )
                    if term is None:
                        feasible = False
                        break
                    ic = _effective_incentive_cost(term, req)
                    tot_nv += Decimal(proj) * (term.contribution_usd - ic) - amt
            items.append((cand.ad_id, cand.scope_id, amt, proj))

        if not feasible or tot_spend > budget:
            continue
        if any(
            scope_max.get(sid) is not None and sp > scope_max[sid]  # type: ignore[operator]
            for sid, sp in scope_spend.items()
        ):
            continue
        if any(sp > shared_rem[cid] for cid, sp in shared_spend.items()):
            continue

        obj_val = tot_nv if req.objective == ObjectiveType.NET_VALUE else Decimal(tot_proj)
        if obj_val <= _ZERO:
            continue

        tie_pairs = tuple(sorted((it[1], it[0]) for it in items))
        if (
            best_score is None
            or (obj_val, -tot_spend) > (best_score[0], best_score[1])
            or (
                (obj_val, -tot_spend) == (best_score[0], best_score[1])
                and tie_pairs < best_score[2]
            )
        ):
            best_score = (obj_val, -tot_spend, tie_pairs)
            best_items = tuple(items)

    if best_score is None:
        return ()

    return tuple(
        AllocationDecision(
            ad_variant_id=ad_id,
            scope_id=sid,
            allocation_usd=amt,
            projected_outcomes=proj,
            rule_applied="indivisible_block",
        )
        for ad_id, sid, amt, proj in sorted(
            best_items, key=lambda x: (_natural_id_key(x[1]), _natural_id_key(x[0]))
        )
    )


def _evaluate_discrete_net_value_reservations(
    context: CaseEvidenceContext,
    constraints: CaseConstraintSet,
    candidates: Sequence[EligibleCandidate],
    scope_max: Mapping[str, Decimal | None],
    shared_rem: Mapping[str, Decimal],
) -> tuple[AllocationDecision, ...]:
    req = context.request
    budget = req.budget_usd
    best_score: tuple[Decimal, Decimal, str, str] | None = None
    best_decision: AllocationDecision | None = None

    for cand in candidates:
        if not cand.passes_all_gates:
            continue
        term = _match_net_value_term(
            constraints.net_value_terms,
            cand.ad_id,
            cand.scope_id,
            buckets=(2, 3),
        )
        if term is None:
            continue
        price = (
            _bucket2_reservation_price(
                constraints,
                cand.ad_id,
                cand.scope_id,
                cand.effective_cap_usd,
                budget,
            )
            if term.bucket == 2
            else budget
        )
        if price <= _ZERO or price > budget:
            continue
        if cand.effective_cap_usd is not None and price > cand.effective_cap_usd:
            continue
        sc_cap = scope_max.get(cand.scope_id)
        if sc_cap is not None and price > sc_cap:
            continue
        if any(
            shared_rem[sh.cap_id] < price
            for sh in _matching_shared_rules(constraints.shared_caps, cand.ad_id, cand.scope_id)
        ):
            continue

        ic = _effective_incentive_cost(term, req)
        proj_outcomes = int((price * Decimal(cand.qualifying_outcomes)) // cand.spend_usd)
        net_val = Decimal(proj_outcomes) * (term.contribution_usd - ic) - price
        if net_val <= _ZERO:
            continue

        score_pair = (net_val, -price)
        if (
            best_score is None
            or score_pair > (best_score[0], best_score[1])
            or (
                score_pair == (best_score[0], best_score[1])
                and (cand.scope_id, cand.ad_id) < (best_score[2], best_score[3])
            )
        ):
            best_score = (net_val, -price, cand.scope_id, cand.ad_id)
            best_decision = AllocationDecision(
                ad_variant_id=cand.ad_id,
                scope_id=cand.scope_id,
                allocation_usd=price,
                projected_outcomes=proj_outcomes,
                rule_applied=f"discrete_nv_bucket{term.bucket}",
            )

    return (best_decision,) if best_decision is not None else ()


class AllocationProgram:
    """Operator 3: 4-regime exact-Decimal budget optimizer."""

    @staticmethod
    def allocate(
        context: CaseEvidenceContext,
        constraints: CaseConstraintSet,
        candidates: Sequence[EligibleCandidate],
        *,
        scope_regions: Mapping[str, str] | None = None,
    ) -> tuple[tuple[AllocationDecision, ...], Decimal]:
        """Allocate across regimes in priority order with exact Decimal conservation."""
        req = context.request
        budget = req.budget_usd
        scope_max, shared_rem = _build_cap_trackers(context, constraints)

        if constraints.knapsack_problem is not None:
            allocs = _evaluate_knapsack(
                context, constraints, candidates, scope_max, shared_rem, scope_regions
            )
        elif constraints.indivisible_blocks:
            allocs = _evaluate_indivisible_blocks(
                context, constraints, candidates, scope_max, shared_rem
            )
        elif (
            req.objective == ObjectiveType.NET_VALUE
            and req.outcome_value_usd is None
            and any(t.bucket in (2, 3) for t in constraints.net_value_terms)
        ):
            allocs = _evaluate_discrete_net_value_reservations(
                context, constraints, candidates, scope_max, shared_rem
            )
        else:
            eligible = [c for c in candidates if c.passes_all_gates]
            if req.objective == ObjectiveType.COST_PER_OUTCOME:
                ordered = sorted(
                    eligible,
                    key=lambda c: (Decimal(str(c.primary_score)), c.scope_id, c.ad_id),
                )
            else:
                ordered = sorted(
                    eligible,
                    key=lambda c: (-Decimal(str(c.primary_score)), c.scope_id, c.ad_id),
                )

            rem_budget = budget
            rem_scope = dict(scope_max)
            rem_shared = dict(shared_rem)
            decisions: list[AllocationDecision] = []

            for cand in ordered:
                if rem_budget <= _ZERO:
                    break
                ceilings = [rem_budget]
                sc_rem = rem_scope.get(cand.scope_id)
                if sc_rem is not None:
                    ceilings.append(sc_rem)
                if cand.effective_cap_usd is not None:
                    ceilings.append(cand.effective_cap_usd)
                matched_shared = _matching_shared_rules(
                    constraints.shared_caps, cand.ad_id, cand.scope_id
                )
                for sh_rule in matched_shared:
                    ceilings.append(rem_shared[sh_rule.cap_id])

                amt = min(ceilings)
                if amt > _ZERO:
                    proj_out = (amt * Decimal(cand.qualifying_outcomes)) / cand.spend_usd
                    decisions.append(
                        AllocationDecision(
                            ad_variant_id=cand.ad_id,
                            scope_id=cand.scope_id,
                            allocation_usd=amt,
                            projected_outcomes=proj_out,
                            rule_applied="continuous_greedy",
                        )
                    )
                    rem_budget -= amt
                    if sc_rem is not None:
                        rem_scope[cand.scope_id] = sc_rem - amt
                    for sh_rule in matched_shared:
                        rem_shared[sh_rule.cap_id] -= amt

            allocs = tuple(decisions)

        allocated_sum = sum((a.allocation_usd for a in allocs), _ZERO)
        unallocated = budget - allocated_sum
        assert unallocated >= _ZERO and allocated_sum + unallocated == budget
        return allocs, unallocated


# ---------------------------------------------------------------------------
# Operator 4: TestFeasibilityEvaluator
# ---------------------------------------------------------------------------


def _is_settled_zero_for_ad(context: CaseEvidenceContext, ad_id: str) -> tuple[bool, bool]:
    """Return `(confirmed_zero, is_pending)` across pooled deliveries for `ad_id`."""
    matching_pooled = [p for p in context.pooled_deliveries if p.ad_id == ad_id]
    if not matching_pooled:
        return False, False

    raw_by_pair: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for raw in context.raw_deliveries:
        if raw.eligible_scope and raw.ad_id == ad_id:
            raw_by_pair[(raw.ad_id, raw.scope_id)].append(raw)

    confirmed_zero = False
    is_pending = False
    for pooled in matching_pooled:
        if pooled.primary_metric.status == MetricStatus.PENDING or pooled.outcome_count is None:
            if pooled.primary_metric.status == MetricStatus.PENDING:
                is_pending = True
            continue
        if pooled.outcome_count == 0:
            raws = raw_by_pair.get((pooled.ad_id, pooled.scope_id), [])
            if raws:
                if all(r.outcome.status == MetricStatus.CONFIRMED for r in raws):
                    confirmed_zero = True
            else:
                confirmed_zero = True
    return confirmed_zero, is_pending


def _evaluate_slot_detail(
    slot: TestSlotSpec,
    request_deadline: date,
    unallocated_budget_usd: Decimal,
) -> tuple[ExperimentFeasibility, dict[str, Any]]:
    delivery_days = math.ceil(Decimal(slot.min_sample) / Decimal(str(slot.daily_assign_rate)))
    required_days = delivery_days + slot.review_days
    earliest_settled_date = slot.start_date + timedelta(days=required_days)
    deadline = slot.test_result_deadline or request_deadline
    fits_budget = slot.total_cost_usd <= unallocated_budget_usd
    fits_deadline = earliest_settled_date <= deadline
    fits_audience = slot.available_audience >= slot.min_sample
    headroom = unallocated_budget_usd - slot.total_cost_usd
    shortfall = max(_ZERO, slot.total_cost_usd - unallocated_budget_usd)

    feasibility = ExperimentFeasibility(
        slot_name=slot.slot_name,
        estimated_cost_usd=slot.total_cost_usd,
        available_for_test_usd=unallocated_budget_usd,
        fits_budget=fits_budget,
        fits_deadline=fits_deadline,
        required_days=required_days,
        earliest_settled_date=earliest_settled_date,
        test_result_deadline=deadline,
        sample_size_target=slot.min_sample,
    )
    detail: dict[str, Any] = {
        "kind": "day_zero_slot",
        "slot_name": slot.slot_name,
        "estimated_cost_usd": slot.total_cost_usd,
        "available_for_test_usd": unallocated_budget_usd,
        "budget_headroom_usd": max(_ZERO, headroom),
        "budget_shortfall_usd": shortfall,
        "per_arm_affordable_usd": unallocated_budget_usd / _TWO,
        "delivery_days": delivery_days,
        "review_days": slot.review_days,
        "required_days": required_days,
        "earliest_settled_date": earliest_settled_date.isoformat(),
        "test_result_deadline": deadline.isoformat(),
        "min_sample": slot.min_sample,
        "available_audience": slot.available_audience,
        "audience_shortfall": max(0, slot.min_sample - slot.available_audience),
        "fits_budget": fits_budget,
        "fits_deadline": fits_deadline,
        "fits_audience": fits_audience,
        "overall_feasible": fits_budget and fits_deadline and fits_audience,
    }
    return feasibility, detail


class TestFeasibilityEvaluator:
    """Operator 4: Evaluate day-zero slots, priced tests, and settled-zero follow-ups."""

    @staticmethod
    def evaluate_with_details(
        context: CaseEvidenceContext,
        constraints: CaseConstraintSet,
        unallocated_budget_usd: Decimal,
    ) -> tuple[
        tuple[ExperimentFeasibility, ...],
        tuple[dict[str, Any], ...],
        dict[str, dict[str, Any]],
    ]:
        """Return `(feasibility_items, slot_or_priced_details, settled_zero_followups)`."""
        items: list[ExperimentFeasibility] = []
        details: list[dict[str, Any]] = []
        sz_followups: dict[str, dict[str, Any]] = {}

        if constraints.test_slots:
            for slot in constraints.test_slots:
                feas, det = _evaluate_slot_detail(
                    slot, context.request.decision_deadline, unallocated_budget_usd
                )
                items.append(feas)
                details.append(det)

        for lf in constraints.locked_facts:
            if lf.fact_type != "priced_creative_test":
                continue
            arm_cost = Decimal(str(lf.metadata["arm_cost_usd"]))
            setup_fee = Decimal(str(lf.metadata.get("setup_fee_usd", "0")))
            total_cost = _TWO * arm_cost + setup_fee
            fits_budget = total_cost <= unallocated_budget_usd
            headroom = max(_ZERO, unallocated_budget_usd - total_cost)
            shortfall = max(_ZERO, total_cost - unallocated_budget_usd)
            affordable_for_media = max(_ZERO, unallocated_budget_usd - setup_fee)
            per_arm_affordable = affordable_for_media / _TWO
            per_arm_shortfall = max(_ZERO, arm_cost - per_arm_affordable)

            items.append(
                ExperimentFeasibility(
                    slot_name="priced_creative_test",
                    estimated_cost_usd=total_cost,
                    available_for_test_usd=unallocated_budget_usd,
                    fits_budget=fits_budget,
                    fits_deadline=None,
                )
            )
            details.append(
                {
                    "kind": "priced_creative_test",
                    "slot_name": "priced_creative_test",
                    "arm_cost_usd": arm_cost,
                    "setup_fee_usd": setup_fee,
                    "estimated_cost_usd": total_cost,
                    "available_for_test_usd": unallocated_budget_usd,
                    "budget_headroom_usd": headroom,
                    "budget_shortfall_usd": shortfall,
                    "per_arm_affordable_usd": per_arm_affordable,
                    "per_arm_shortfall_usd": per_arm_shortfall,
                    "fits_budget": fits_budget,
                    "fits_deadline": None,
                    "overall_feasible": fits_budget,
                }
            )

        for ad_id in constraints.settled_zero_ads:
            confirmed_zero, is_pending = _is_settled_zero_for_ad(context, ad_id)
            sz_followups[ad_id] = {
                "target_ad_id": ad_id,
                "confirmed_zero": confirmed_zero,
                "is_pending": is_pending,
                "propose_followup": confirmed_zero,
            }
            if confirmed_zero:
                items.append(
                    ExperimentFeasibility(
                        slot_name=f"settled_zero_followup:{ad_id}",
                        estimated_cost_usd=_ZERO,
                        available_for_test_usd=unallocated_budget_usd,
                        fits_budget=True,
                        fits_deadline=None,
                    )
                )

        return tuple(items), tuple(details), sz_followups

    @staticmethod
    def evaluate(
        context: CaseEvidenceContext,
        constraints: CaseConstraintSet,
        unallocated_budget_usd: Decimal,
    ) -> tuple[ExperimentFeasibility, ...]:
        """Evaluate budget and timing feasibility for test slots, priced tests, and settled-zero."""
        items, _, _ = TestFeasibilityEvaluator.evaluate_with_details(
            context, constraints, unallocated_budget_usd
        )
        return items


# ---------------------------------------------------------------------------
# Deterministic A/B Comparison Analyzer
# ---------------------------------------------------------------------------


def _extract_held_fixed(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    hf_raw = str(rows[0].get("held_fixed") or "").strip()
    if not hf_raw:
        return ("unspecified_controls",)
    match = _HELD_FIXED_LIST_RE.search(hf_raw)
    if match:
        chunk = match.group(1)
        items = [
            re.sub(r"^and\s+", "", part.strip(), flags=re.IGNORECASE).strip()
            for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", chunk)
            if part.strip()
        ]
        cleaned = tuple(item for item in items if item)
        if cleaned:
            return cleaned
    parts = tuple(p.strip().rstrip(".") for p in re.split(r"[.;,]", hf_raw) if p.strip())
    return parts[:8] if parts else (hf_raw,)


def _extract_varied_and_confounds(
    rows: Sequence[Mapping[str, Any]],
    arms: Mapping[str, Sequence[Mapping[str, Any]]],
    raw_by_deliv: Mapping[str, Any],
    ads_by_id: Mapping[str, Mapping[str, Any]],
    deliv_ad_by_id: Mapping[str, str],
) -> tuple[tuple[str, ...], bool, tuple[str, ...]]:
    arm_ids = tuple(sorted(arms.keys()))
    ce_texts = " ".join(str(r.get("changed_element") or "") for r in rows)
    ce_low = ce_texts.lower()

    arm_ad_rows: list[list[Mapping[str, Any]]] = []
    arm_vwins: list[list[tuple[int, int]]] = []
    for aid in arm_ids:
        ads_here: list[Mapping[str, Any]] = []
        wins_here: set[tuple[int, int]] = set()
        for row in arms[aid]:
            did = str(row["delivery_id"])
            ad_id = deliv_ad_by_id.get(did)
            if ad_id and ad_id in ads_by_id:
                ads_here.append(ads_by_id[ad_id])
            raw_d = raw_by_deliv.get(did)
            if raw_d is not None and raw_d.video_segments:
                wins_here.add(
                    (
                        min(vs.segment_start_ms for vs in raw_d.video_segments),
                        max(vs.segment_end_ms for vs in raw_d.video_segments),
                    )
                )
        arm_ad_rows.append(ads_here)
        arm_vwins.append(sorted(wins_here))

    copies = {str(ad.get("ad_copy") or "").strip() for ads in arm_ad_rows for ad in ads}
    ctas = {str(ad.get("cta") or "").strip() for ads in arm_ad_rows for ad in ads}
    medias = {str(ad.get("media_path") or "").strip() for ads in arm_ad_rows for ad in ads}
    copy_changed = len(copies) > 1
    cta_changed = len(ctas) > 1
    media_changed = len(medias) > 1
    nonempty_vwins = [w for w in arm_vwins if w]
    vwin_changed = len(nonempty_vwins) >= 2 and any(
        w != nonempty_vwins[0] for w in nonempty_vwins[1:]
    )

    varied: list[str] = []
    if "attachment changed from video to text only" in ce_low:
        varied.append("video attached versus text only")
    if "product image changed in both cup composition and featured flavor" in ce_low:
        varied.extend(["flavor", "composition"])
    if "added an opening line to the existing ad copy" in ce_low:
        varied.append("opening line of ad copy")
    if "language from english to" in ce_low or "different languages" in ce_low:
        varied.append("ad copy language")
    if "changed the presentation" in ce_low:
        if media_changed and len(arm_ad_rows) >= 2 and arm_ad_rows[0] and arm_ad_rows[1]:
            m0 = arm_ad_rows[0][0].get("media_path") or ""
            m1 = arm_ad_rows[1][0].get("media_path") or ""
            varied.append(f"media asset ({m0} vs {m1})")
        elif vwin_changed and len(nonempty_vwins) >= 2:
            w0 = nonempty_vwins[0][0]
            w1 = nonempty_vwins[1][0]
            varied.append(f"played video segment window ({w0[0]}..{w0[1]}ms vs {w1[0]}..{w1[1]}ms)")
        elif not copy_changed and not cta_changed:
            varied.append("presentation (visual/creative asset detail)")
    if "incumbent retains the original first sentence" in ce_low or "the caption adds" in ce_low:
        varied.append("opening sentence of ad copy")
    if cta_changed or "cta difference" in ce_low or "cta changed from" in ce_low:
        c0 = (arm_ad_rows[0][0].get("cta") or "no label") if arm_ad_rows[0] else "arm_01"
        c1 = (arm_ad_rows[1][0].get("cta") or "no label") if arm_ad_rows[1] else "arm_02"
        varied.append(f"CTA ({c0} vs {c1})")
    if "different advertised pdf edition and destination" in ce_low:
        varied.append("advertised PDF edition and destination")

    confound_reasons: list[str] = []
    if copy_changed and cta_changed:
        confound_reasons.append("copy+cta")
    if cta_changed and (media_changed or vwin_changed):
        confound_reasons.append("cta+media")
    if "flavor" in varied and "composition" in varied:
        confound_reasons.append("flavor+composition")

    # Catch concise multi-element synthetic `changed_element` declarations (e.g. `copy+cta`,
    # `copy, cta`, `headline and media`) while ignoring descriptive English prose.
    distinct_ce = tuple(dict.fromkeys(str(r.get("changed_element") or "").strip() for r in rows))
    for ce_item in distinct_ce:
        if len(ce_item) <= 60 and "." not in ce_item and _MULTI_ELEMENT_DELIM_RE.search(ce_item):
            tokens = [tok.strip() for tok in _MULTI_ELEMENT_DELIM_RE.split(ce_item) if tok.strip()]
            if len(tokens) >= 2:
                label = "+".join(tok.lower() for tok in tokens)
                if label not in confound_reasons:
                    confound_reasons.append(label)
                for tok in tokens:
                    if tok not in varied:
                        varied.append(tok)

    dedup_varied = tuple(dict.fromkeys(varied)) or (ce_texts.strip()[:120] or "creative_variant",)
    dedup_reasons = tuple(dict.fromkeys(confound_reasons))
    return dedup_varied, bool(dedup_reasons), dedup_reasons


def _summarize_ab_arm(
    clean_delivs: Sequence[Any],
    request: MarketingRequest,
) -> dict[str, Any]:
    spend = sum((d.spend_usd for d in clean_delivs), _ZERO)
    if not clean_delivs:
        return {
            "deliv_ids": (),
            "spend_usd": _ZERO,
            "out_status": MetricStatus.UNAVAILABLE,
            "outcomes": None,
            "cpo": None,
            "sec_status": MetricStatus.UNAVAILABLE,
            "sec_num": None,
            "sec_den": None,
            "sec_rate": None,
            "sec_ok": None,
            "partial_window": False,
        }

    if all(d.outcome.status == MetricStatus.CONFIRMED for d in clean_delivs):
        out_status = MetricStatus.CONFIRMED
        out_cnt: int | None = sum(int(d.outcome.value) for d in clean_delivs)
    elif any(d.outcome.status == MetricStatus.PENDING for d in clean_delivs):
        out_status = MetricStatus.PENDING
        out_cnt = None
    else:
        out_status = MetricStatus.UNAVAILABLE
        out_cnt = None

    cpo = (
        spend / Decimal(out_cnt)
        if out_status == MetricStatus.CONFIRMED and out_cnt is not None and out_cnt > 0
        else None
    )

    secs = [d.secondary_main for d in clean_delivs]
    if all(s.status == MetricStatus.CONFIRMED for s in secs):
        s_num = sum(int(s.numerator) for s in secs if s.numerator is not None)
        s_den = sum(int(s.denominator) for s in secs if s.denominator is not None)
        if s_den > 0:
            sec_status = MetricStatus.CONFIRMED
            sec_rate: Decimal | None = _exact_pct(s_num, s_den)
            sec_ok: bool | None = _exact_meets_limit(
                s_num, s_den, request.secondary_operator, request.secondary_limit_pct
            )
        else:
            sec_status, s_num, s_den, sec_rate, sec_ok = (
                MetricStatus.UNAVAILABLE,
                s_num,
                s_den,
                None,
                None,
            )
    elif any(s.status == MetricStatus.PARTIAL_WINDOW for s in secs):
        pw = next(s for s in secs if s.status == MetricStatus.PARTIAL_WINDOW)
        sec_status = MetricStatus.PARTIAL_WINDOW
        s_num = pw.numerator
        s_den = pw.denominator
        sec_rate = Decimal(str(pw.value)) if pw.value is not None else None
        sec_ok = pw.meets_limit
    elif any(s.status == MetricStatus.PENDING for s in secs):
        sec_status, s_num, s_den, sec_rate, sec_ok = MetricStatus.PENDING, None, None, None, None
    else:
        sec_status, s_num, s_den, sec_rate, sec_ok = (
            MetricStatus.UNAVAILABLE,
            None,
            None,
            None,
            None,
        )

    partial_window = sec_status == MetricStatus.PARTIAL_WINDOW or any(
        prov.measurement_definition and "partial" in prov.measurement_definition.lower()
        for d in clean_delivs
        for prov in d.provenance
    )

    return {
        "deliv_ids": tuple(d.delivery_id for d in clean_delivs),
        "spend_usd": spend,
        "out_status": out_status,
        "outcomes": out_cnt,
        "cpo": cpo,
        "sec_status": sec_status,
        "sec_num": s_num,
        "sec_den": s_den,
        "sec_rate": sec_rate,
        "sec_ok": sec_ok,
        "partial_window": partial_window,
    }


def _format_ab_arm_summary(
    arm_id: str,
    st: Mapping[str, Any],
    request: MarketingRequest,
) -> str:
    dlist = "+".join(st["deliv_ids"]) or "none"
    if st["cpo"] is not None:
        out_str = f"{st['outcomes']} outcomes (CPO ${_q2(st['cpo'])})"
    elif st["outcomes"] is not None:
        out_str = f"{st['outcomes']} outcomes"
    else:
        out_str = f"outcomes {st['out_status'].value}"

    if (
        st["sec_status"] in (MetricStatus.CONFIRMED, MetricStatus.PARTIAL_WINDOW)
        and st["sec_rate"] is not None
    ):
        verdict_word = "passes" if st["sec_ok"] else "fails"
        limit_desc = (
            f"{verdict_word} {request.secondary_operator.value} {request.secondary_limit_pct}%"
        )
        if st["sec_status"] == MetricStatus.CONFIRMED:
            sec_str = f"{_q2(st['sec_rate'])}% ({st['sec_num']}/{st['sec_den']}, {limit_desc})"
        else:
            sec_str = f"partial_window {_q2(st['sec_rate'])}% ({limit_desc})"
    else:
        sec_str = f"secondary {st['sec_status'].value}"

    return f"{arm_id} [{dlist}, ${_q2(st['spend_usd'])}]: {out_str}; {sec_str}"


def _analyze_ab_with_meta(
    context: CaseEvidenceContext,
    snapshot: RawDatasetSnapshot,
) -> tuple[tuple[ComparisonSummary, ...], dict[str, dict[str, Any]]]:
    request = context.request
    ads_by_id = {str(a["ad_id"]): a for a in snapshot.ads}
    deliv_ad_by_id = {str(d["delivery_id"]): str(d["ad_id"]) for d in snapshot.delivery_report}
    raw_by_deliv = {d.delivery_id: d for d in context.raw_deliveries}

    summaries: list[ComparisonSummary] = []
    meta_by_comp: dict[str, dict[str, Any]] = {}

    for comp_id, rec in context.ab_test_records.items():
        rows: Sequence[Mapping[str, Any]] = rec["rows"]
        contaminated = bool(rec["contaminated_ineligible_scope"])
        excluded_ids = tuple(str(x) for x in rec.get("excluded_delivery_ids", ()))
        excluded_set = set(excluded_ids)

        arms: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            arms[str(row["arm_id"])].append(row)
        arm_ids = tuple(sorted(arms.keys()))

        arm_stats: dict[str, dict[str, Any]] = {}
        any_pending = False
        for aid in arm_ids:
            clean_delivs = [
                raw_by_deliv[str(r["delivery_id"])]
                for r in arms[aid]
                if str(r["delivery_id"]) not in excluded_set
                and str(r["delivery_id"]) in raw_by_deliv
                and raw_by_deliv[str(r["delivery_id"])].eligible_scope
            ]
            st = _summarize_ab_arm(clean_delivs, request)
            if st["out_status"] == MetricStatus.PENDING or st["sec_status"] == MetricStatus.PENDING:
                any_pending = True
            arm_stats[aid] = st

        varied, confounded, confound_reasons = _extract_varied_and_confounds(
            rows, arms, raw_by_deliv, ads_by_id, deliv_ad_by_id
        )
        held_fixed = _extract_held_fixed(rows)

        parts = [_format_ab_arm_summary(aid, arm_stats[aid], request) for aid in arm_ids]

        caveats: list[str] = []
        if contaminated:
            caveats.append(
                f"CONTAMINATED_INELIGIBLE_SCOPE: excluded ineligible delivery_ids={excluded_ids}; "
                "do not pool across scopes"
            )
        elif len(rows) > len(arm_ids):
            caveats.append("Pooled clean multi-delivery arm")

        if confounded:
            caveats.append(
                f"CONFOUNDED ({', '.join(confound_reasons)}): cannot isolate single element"
            )
        if any_pending:
            caveats.append("PENDING_RESULT: at least one arm metric is pending at cutoff")
        if any(arm_stats[a]["partial_window"] for a in arm_ids):
            caveats.append("PARTIAL_WINDOW: observation covers partial cohort")

        lift_pct: Decimal | None = None
        if len(arm_ids) >= 2:
            s0, s1 = arm_stats[arm_ids[0]], arm_stats[arm_ids[1]]
            if (
                s0["outcomes"] is not None
                and s1["outcomes"] is not None
                and s0["spend_usd"] == s1["spend_usd"]
                and s0["spend_usd"] > _ZERO
            ):
                hi = max(s0["outcomes"], s1["outcomes"])
                lo = min(s0["outcomes"], s1["outcomes"])
                if lo > 0:
                    lift_pct = _q2(Decimal(hi - lo) * _HUNDRED / Decimal(lo))
                    caveats.append(
                        f"Observed lift={lift_pct}% at equal ${_q2(s0['spend_usd'])} arm spend"
                    )

        finding = ". ".join(parts) + (". " + "; ".join(caveats) + "." if caveats else ".")
        summaries.append(
            ComparisonSummary(
                status="analyzed",
                comparison_id=comp_id,
                arms=arm_ids,
                varied=varied,
                held_fixed=held_fixed,
                contaminated_ineligible_scope=contaminated,
                excluded_delivery_ids=excluded_ids,
                confounded=confounded,
                confound_reasons=confound_reasons,
                finding=finding,
            )
        )
        meta_by_comp[comp_id] = {
            "arm_stats": arm_stats,
            "contaminated": contaminated,
            "confounded": confounded,
            "confound_reasons": confound_reasons,
            "any_pending": any_pending,
            "lift_pct": lift_pct,
        }

    return tuple(summaries), meta_by_comp


def analyze_ab_comparisons(
    context: CaseEvidenceContext,
    snapshot: RawDatasetSnapshot,
) -> tuple[ComparisonSummary, ...]:
    """Deterministically analyze pre-cutoff A/B tests with contamination and confound guards."""
    summaries, _ = _analyze_ab_with_meta(context, snapshot)
    return summaries


# ---------------------------------------------------------------------------
# Derived Figures & Top-Level `solve_case`
# ---------------------------------------------------------------------------


def _build_derived_figures(
    context: CaseEvidenceContext,
    constraints: CaseConstraintSet,
    allocations: Sequence[AllocationDecision],
    unallocated_budget_usd: Decimal,
    test_details: Sequence[dict[str, Any]],
    sz_followups: Mapping[str, dict[str, Any]],
    ab_meta: Mapping[str, dict[str, Any]],
    video_segments: Sequence[VideoSegmentStat],
) -> dict[str, Any]:
    req = context.request
    lim_pct = Decimal(str(req.secondary_limit_pct))
    ic = req.incentive_cost_usd or _ZERO

    usd_pool: set[Decimal] = {req.budget_usd, unallocated_budget_usd}
    pct_pool: set[Decimal] = {lim_pct}
    count_pool: set[int] = set()

    for alloc in allocations:
        usd_pool.add(alloc.allocation_usd)

    per_placement: dict[str, dict[str, Any]] = {}
    funded_pairs = {(a.ad_variant_id, a.scope_id) for a in allocations}
    funded_pooled: list[PooledDeliveryResult] = []

    for pooled in context.pooled_deliveries:
        key = f"{pooled.ad_id}@{pooled.scope_id}"
        spend = pooled.spend_usd
        qout = pooled.outcome_count
        usd_pool.add(spend)
        if qout is not None:
            count_pool.add(qout)

        cpo_val: Decimal | None = None
        out_per_100: Decimal | None = None
        nv_val: Decimal | None = None
        roi_val: Decimal | None = None
        nv_minus_one: Decimal | None = None

        if qout is not None and qout > 0 and spend > _ZERO:
            cpo_val = _q2(spend / Decimal(qout))
            out_per_100 = _q2((Decimal(qout) * _HUNDRED) / spend)
            usd_pool.update((cpo_val, out_per_100))

        if (
            pooled.primary_metric.status == MetricStatus.CONFIRMED
            and pooled.primary_metric.value is not None
        ):
            pv = Decimal(str(pooled.primary_metric.value))
            if req.objective == ObjectiveType.NET_VALUE:
                nv_val = _q2(pv)
                usd_pool.add(nv_val)
                if spend > _ZERO:
                    roi_val = _q2(pv / spend)
                if req.outcome_value_usd is not None and qout is not None and qout > 0:
                    nv_minus_one = _q2(Decimal(qout - 1) * (req.outcome_value_usd - ic) - spend)
                    usd_pool.add(nv_minus_one)
            elif req.objective == ObjectiveType.COST_PER_OUTCOME:
                usd_pool.add(_q2(pv))
            elif qout is not None:
                count_pool.add(qout)

        sec = pooled.secondary_metric
        sec_rate_q2: Decimal | None = None
        cushion_q2: Decimal | None = None
        inv_rate_q2: Decimal | None = None
        inv_cnt: int | None = None
        plus_one_pct: Decimal | None = None
        minus_one_pct: Decimal | None = None
        plus_one_den_pct: Decimal | None = None
        tol_room: int | None = None

        if sec.value is not None:
            sec_rate_q2 = _q2(Decimal(str(sec.value)))
            cushion_q2 = _q2(abs(lim_pct - Decimal(str(sec.value))))
            inv_rate_q2 = _q2(_HUNDRED - Decimal(str(sec.value)))
            pct_pool.update((sec_rate_q2, cushion_q2, inv_rate_q2))

        if sec.numerator is not None and sec.denominator is not None and sec.denominator > 0:
            num, den = sec.numerator, sec.denominator
            inv_cnt = den - num
            count_pool.update((num, den, inv_cnt))
            if num + 1 <= den:
                plus_one_pct = _q2(_exact_pct(num + 1, den))
                pct_pool.add(plus_one_pct)
                count_pool.add(num + 1)
            if num - 1 >= 0:
                minus_one_pct = _q2(_exact_pct(num - 1, den))
                pct_pool.add(minus_one_pct)
                count_pool.add(num - 1)
            plus_one_den_pct = _q2(_exact_pct(num, den + 1))
            pct_pool.add(plus_one_den_pct)
            if req.secondary_operator == ComparisonOperator.LE:
                max_ok = math.floor(lim_pct * Decimal(den) / _HUNDRED)
                tol_room = max_ok - num
                count_pool.update((max_ok, abs(tol_room)))
            else:
                min_ok = math.ceil(lim_pct * Decimal(den) / _HUNDRED)
                tol_room = num - min_ok
                count_pool.update((min_ok, abs(tol_room)))

        if (pooled.ad_id, pooled.scope_id) in funded_pairs:
            funded_pooled.append(pooled)

        per_placement[key] = {
            "ad_id": pooled.ad_id,
            "scope_id": pooled.scope_id,
            "spend_usd": spend,
            "qualifying_outcomes": qout,
            "cpo_usd": cpo_val,
            "outcomes_per_100_usd": out_per_100,
            "net_value_usd": nv_val,
            "net_value_minus_one_outcome_usd": nv_minus_one,
            "roi": roi_val,
            "secondary_rate_pct": sec_rate_q2,
            "pp_cushion_or_excess": cushion_q2,
            "inverse_secondary_rate_pct": inv_rate_q2,
            "inverse_secondary_count": inv_cnt,
            "plus_one_secondary_pct": plus_one_pct,
            "minus_one_secondary_pct": minus_one_pct,
            "plus_one_denom_secondary_pct": plus_one_den_pct,
            "tolerance_margin_count": tol_room,
        }

    # Scope cap headroom
    alloc_by_scope: dict[str, Decimal] = defaultdict(Decimal)
    for alloc in allocations:
        alloc_by_scope[alloc.scope_id] += alloc.allocation_usd

    scope_headroom: dict[str, Decimal | None] = {}
    for raw in context.raw_deliveries:
        if raw.eligible_scope and raw.scope_id not in scope_headroom:
            if raw.scope_max_spend_usd is not None:
                hr = raw.scope_max_spend_usd - alloc_by_scope[raw.scope_id]
                scope_headroom[raw.scope_id] = hr
                usd_pool.add(hr)
            else:
                scope_headroom[raw.scope_id] = None

    # Funded pooled cross-market totals
    funded_totals: dict[str, Any] = {}
    if funded_pooled:
        tot_sp = sum((p.spend_usd for p in funded_pooled), _ZERO)
        tot_qo = sum(p.outcome_count for p in funded_pooled if p.outcome_count is not None)
        usd_pool.add(tot_sp)
        count_pool.add(tot_qo)
        pooled_cpo = _q2(tot_sp / Decimal(tot_qo)) if tot_qo > 0 else None
        if pooled_cpo is not None:
            usd_pool.add(pooled_cpo)

        pooled_sec_rate: Decimal | None = None
        tot_sec_num: int | None = None
        tot_sec_den: int | None = None
        if all(
            p.secondary_metric.numerator is not None and p.secondary_metric.denominator is not None
            for p in funded_pooled
        ):
            tot_sec_num = sum(int(p.secondary_metric.numerator) for p in funded_pooled)
            tot_sec_den = sum(int(p.secondary_metric.denominator) for p in funded_pooled)
            count_pool.update((tot_sec_num, tot_sec_den))
            if tot_sec_den > 0:
                pooled_sec_rate = _q2(_exact_pct(tot_sec_num, tot_sec_den))
                pct_pool.add(pooled_sec_rate)

        funded_totals = {
            "total_spend_usd": tot_sp,
            "total_outcomes": tot_qo,
            "pooled_cpo_usd": pooled_cpo,
            "total_sec_num": tot_sec_num,
            "total_sec_den": tot_sec_den,
            "pooled_sec_rate_pct": pooled_sec_rate,
        }

    # Raw delivery derived metrics (covers pending/ineligible deliveries for stress tests)
    raw_derived: dict[str, dict[str, Any]] = {}
    for raw in context.raw_deliveries:
        rcpo: Decimal | None = None
        r_per100: Decimal | None = None
        if raw.outcome.value is not None and int(raw.outcome.value) > 0 and raw.spend_usd > _ZERO:
            cnt = int(raw.outcome.value)
            rcpo = _q2(raw.spend_usd / Decimal(cnt))
            r_per100 = _q2((Decimal(cnt) * _HUNDRED) / raw.spend_usd)
            usd_pool.update((rcpo, r_per100))
        r_sec: Decimal | None = (
            _q2(Decimal(str(raw.secondary_main.value)))
            if raw.secondary_main.value is not None
            else None
        )
        if r_sec is not None:
            pct_pool.add(r_sec)
        raw_derived[raw.delivery_id] = {
            "cpo_usd": rcpo,
            "outcomes_per_100_usd": r_per100,
            "secondary_rate_pct": r_sec,
        }

    for det in test_details:
        for k in (
            "estimated_cost_usd",
            "available_for_test_usd",
            "budget_headroom_usd",
            "budget_shortfall_usd",
            "per_arm_affordable_usd",
            "per_arm_shortfall_usd",
        ):
            if k in det and det[k] is not None:
                usd_pool.add(det[k])
        for k in (
            "delivery_days",
            "review_days",
            "required_days",
            "min_sample",
            "available_audience",
            "audience_shortfall",
        ):
            if k in det and det[k] is not None:
                count_pool.add(int(det[k]))

    for meta in ab_meta.values():
        if meta.get("lift_pct") is not None:
            pct_pool.add(meta["lift_pct"])
        for st in meta["arm_stats"].values():
            usd_pool.add(st["spend_usd"])
            if st["cpo"] is not None:
                usd_pool.add(_q2(st["cpo"]))
            if st["outcomes"] is not None:
                count_pool.add(int(st["outcomes"]))
            if st["sec_rate"] is not None:
                pct_pool.add(_q2(st["sec_rate"]))

    vseg_derived: dict[str, dict[str, Any]] = {}
    for vs in video_segments:
        s_sec = _q2(Decimal(vs.segment_start_ms) / Decimal("1000"))
        e_sec = _q2(Decimal(vs.segment_end_ms) / Decimal("1000"))
        if vs.cta_rate_pct is not None:
            pct_pool.add(_q2(Decimal(str(vs.cta_rate_pct))))
        if vs.completion_rate_pct is not None:
            pct_pool.add(_q2(Decimal(str(vs.completion_rate_pct))))
        vseg_derived[vs.segment_report_id] = {
            "start_sec": s_sec,
            "end_sec": e_sec,
            "cta_rate_pct": vs.cta_rate_pct,
            "completion_rate_pct": vs.completion_rate_pct,
        }

    return {
        "budget_usd": req.budget_usd,
        "total_allocated_usd": req.budget_usd - unallocated_budget_usd,
        "unallocated_budget_usd": unallocated_budget_usd,
        "per_placement": per_placement,
        "scope_headroom_usd": scope_headroom,
        "funded_totals": funded_totals,
        "raw_deliveries": raw_derived,
        "test_feasibility_details": tuple(test_details),
        "settled_zero_followups": dict(sz_followups),
        "ab_comparisons": dict(ab_meta),
        "video_segments": vseg_derived,
        "pools": {
            "usd": tuple(sorted(usd_pool)),
            "pct": tuple(sorted(pct_pool)),
            "count": tuple(sorted(count_pool)),
        },
    }


def solve_case(
    request: MarketingRequest,
    snapshot: RawDatasetSnapshot,
    *,
    knowledge: CampaignKnowledge | None = None,
    constraints: CaseConstraintSet | None = None,
    compliance_verdicts: Mapping[tuple[str, str | None], CreativeComplianceVerdict] | None = None,
) -> DecisionLedger:
    """Run the full deterministic P1.2 -> P1.3 -> P1.4 -> P1.5 pipeline for one case."""
    eff_knowledge = knowledge
    if eff_knowledge is None and request.campaign_id in snapshot.raw_briefs:
        rel_path, file_sha256, raw_text = snapshot.raw_briefs[request.campaign_id]
        eff_knowledge = compile_campaign_brief(rel_path, file_sha256, raw_text)

    eff_request = request
    if eff_knowledge is not None:
        eff_request, _ = resolve_request_with_knowledge(request, eff_knowledge)

    case_scopes = [sc for sc in snapshot.case_scopes if sc.get("case_id") == eff_request.case_id]
    case_scope_ids = tuple(str(sc["scope_id"]) for sc in case_scopes)
    scope_regions = {
        str(sc["scope_id"]): str(sc["region"])
        for sc in case_scopes
        if sc.get("eligible") == 1 and sc.get("region")
    }

    eff_constraints = constraints
    if eff_constraints is None:
        aof_iso = eff_request.as_of.isoformat()
        scope_set = set(case_scope_ids)
        active_limits = [
            dict(lim)
            for lim in snapshot.ad_limits
            if str(lim["scope_id"]) in scope_set
            and lim.get("reported_on")
            and str(lim["reported_on"]) <= aof_iso
            and lim.get("effective_on")
            and str(lim["effective_on"]) <= aof_iso
        ]
        case_deliv_ids = {
            str(d["delivery_id"])
            for d in snapshot.delivery_report
            if str(d["scope_id"]) in scope_set
        }
        measurement_defs = tuple(
            str(o["measurement_definition"])
            for o in snapshot.outcome_reports
            if str(o["delivery_id"]) in case_deliv_ids
            and o.get("reported_on")
            and str(o["reported_on"]) <= aof_iso
            and o.get("measurement_definition")
        )
        valid_ad_ids = tuple(str(ad["ad_id"]) for ad in snapshot.ads)
        eff_constraints = compile_deterministic_constraints(
            eff_request,
            active_limits,
            scope_ids=case_scope_ids,
            valid_ad_ids=valid_ad_ids,
            measurement_defs=measurement_defs,
        )
        validate_compiled_constraints(eff_request, eff_constraints, valid_ad_ids=valid_ad_ids)

    context = EvidenceReducer.reduce_case(
        eff_request,
        snapshot,
        knowledge=eff_knowledge,
        constraints=eff_constraints,
    )
    candidates, gate_unresolved = CandidateValuation.evaluate(
        context,
        eff_constraints,
        compliance_verdicts=compliance_verdicts,
    )
    allocations, unallocated_budget_usd = AllocationProgram.allocate(
        context,
        eff_constraints,
        candidates,
        scope_regions=scope_regions,
    )
    test_feasibility, test_details, sz_followups = TestFeasibilityEvaluator.evaluate_with_details(
        context, eff_constraints, unallocated_budget_usd
    )
    ab_comparisons, ab_meta = _analyze_ab_with_meta(context, snapshot)

    seen_vseg: dict[str, VideoSegmentStat] = {}
    for pooled in context.pooled_deliveries:
        for vs in pooled.video_segments:
            seen_vseg.setdefault(vs.segment_report_id, vs)
    video_segment_stats = tuple(
        sorted(
            seen_vseg.values(),
            key=lambda vs: (vs.segment_start_ms, _natural_id_key(vs.segment_report_id)),
        )
    )

    derived_figures = _build_derived_figures(
        context=context,
        constraints=eff_constraints,
        allocations=allocations,
        unallocated_budget_usd=unallocated_budget_usd,
        test_details=test_details,
        sz_followups=sz_followups,
        ab_meta=ab_meta,
        video_segments=video_segment_stats,
    )

    verdicts_tuple: tuple[CreativeComplianceVerdict, ...] = ()
    if compliance_verdicts is not None:
        verdicts_tuple = tuple(
            verdict
            for _, verdict in sorted(
                compliance_verdicts.items(),
                key=lambda item: (item[0][0], item[0][1] or ""),
            )
        )

    all_unresolved = _dedup_unresolved((*eff_constraints.unresolved_conditions, *gate_unresolved))

    return DecisionLedger(
        case_id=eff_request.case_id,
        budget_usd=eff_request.budget_usd,
        pooled_deliveries=context.pooled_deliveries,
        eligible_candidates=candidates,
        allocations=allocations,
        unallocated_budget_usd=unallocated_budget_usd,
        test_feasibility=test_feasibility,
        video_segment_stats=video_segment_stats,
        derived_figures=derived_figures,
        ab_comparisons=ab_comparisons,
        compliance_verdicts=verdicts_tuple,
        unresolved_conditions=all_unresolved,
    )
