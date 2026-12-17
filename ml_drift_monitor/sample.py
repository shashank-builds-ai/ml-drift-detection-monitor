"""Seeded synthetic sample data — clearly labelled, not real users.

The generator produces a fictional subscription dataset. With
``drift=True`` it injects known shifts (older/younger mix, income jump,
plan-mix change, a new region, more missing values) so the demo and
tests can verify the monitor actually catches drift.
"""

from __future__ import annotations

import random
from typing import Any

Row = dict[str, Any]

_PLANS = ["basic", "plus", "premium"]
_REGIONS = ["north", "south", "east", "west"]


def generate(n: int = 1000, seed: int = 42, drift: bool = False) -> list[Row]:
    rng = random.Random(seed)
    rows: list[Row] = []
    for _ in range(n):
        if drift:
            age = rng.gauss(31, 7)          # younger cohort arrives
            income = rng.gauss(92000, 18000)  # income distribution jumps
            plan = rng.choices(_PLANS, weights=[0.2, 0.35, 0.45])[0]
            region = rng.choices(_REGIONS + ["central"],
                                 weights=[0.22, 0.22, 0.22, 0.22, 0.12])[0]
            missing_p = 0.12
        else:
            age = rng.gauss(42, 11)
            income = rng.gauss(68000, 15000)
            plan = rng.choices(_PLANS, weights=[0.5, 0.32, 0.18])[0]
            region = rng.choice(_REGIONS)
            missing_p = 0.02
        rows.append({
            "age": round(max(18.0, age), 1),
            "income": None if rng.random() < missing_p else round(max(15000.0, income), 2),
            "tenure_months": rng.randint(1, 72),
            "plan": plan,
            "region": region,
        })
    return rows
