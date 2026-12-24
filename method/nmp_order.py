#!/usr/bin/env python3
"""NMP ordering.

NMP keeps NDP's option order and the same GA search. The added step is the
workload order inside each option: take a LambdaRank ranking and keep only
workloads that belong to that option's evaluation pool, preserving rank.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence


def restrict_order_to_pool(ranked: Sequence[str], pool: Sequence[str]) -> List[str]:
    """LambdaRank order filtered to the pool; pool members missing from the ranking go last."""
    pool_set = set(pool)
    ordered = [w for w in ranked if w in pool_set]
    seen = set(ordered)
    for w in pool:
        if w not in seen:
            ordered.append(w)
            seen.add(w)
    return ordered


def nmp_orders_from_rankings(
    rankings: Sequence[Sequence[str]],
    pool: Sequence[str],
) -> List[List[str]]:
    """One NMP workload order per ranking column (one per repeat)."""
    return [restrict_order_to_pool(ranked, pool) for ranked in rankings]


def option_order_by_probability(
    options: Iterable[str],
    option_probability: Dict[str, float],
) -> List[str]:
    """Higher option probability is tested first. Ties keep the input order."""
    return sorted(options, key=lambda name: (-option_probability.get(name, 0.0), name))
