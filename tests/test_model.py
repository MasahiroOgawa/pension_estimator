from pathlib import Path

import numpy as np
import pytest

from pension_estimator.config import load
from pension_estimator.model import MONTHS

RULES = load(Path(__file__).parents[1] / "config/default.toml").rules
D = np.arange(61 * MONTHS, 100 * MONTHS + 1)
S_OPT, T_OPT = RULES.optimum(D)


def test_feasible_starts_skip_short_deferral():
    s = set(RULES.feasible_starts().tolist())
    assert 65 * MONTHS in s and 66 * MONTHS in s
    assert not any(65 * MONTHS + k in s for k in range(1, 12))


@pytest.mark.parametrize("a, r", [(60, 0.76), (65, 1.0), (70, 1.42), (75, 1.84)])
def test_rate_endpoints(a, r):
    assert RULES.rate(a * MONTHS) == pytest.approx(r)


@pytest.mark.parametrize("a, years, months", [(60, 80, 10), (70, 81, 11), (75, 86, 11)])
def test_breakeven_against_65(a, years, months):
    assert RULES.breakeven(a * MONTHS, RULES.normal_m) == pytest.approx(years * MONTHS + months, abs=0.5)


def test_optimum_never_65():
    assert not np.any(S_OPT == RULES.normal_m)


def test_jump_matches_closed_form():
    first_late = D[np.flatnonzero(S_OPT > RULES.normal_m)[0]]
    assert abs(first_late - RULES.jump_death_age()) <= 1


def test_interior_optimum_matches_stationary_point():
    lo, hi = RULES.corner_death_ages()
    jump = RULES.jump_death_age()
    for d, s in zip(D, S_OPT):
        if lo + 1 < d < jump - 1:
            assert abs(s - RULES.branch_optimum(d, RULES.early_reduction_per_month)) <= 1
        elif jump + 1 < d < hi - 1:
            assert abs(s - RULES.branch_optimum(d, RULES.late_increase_per_month)) <= 1


def test_optimum_dominates_every_fixed_start():
    totals = RULES.total(RULES.feasible_starts()[None, :], D[:, None])
    assert np.all(T_OPT >= totals.max(axis=1) - 1e-9)


def test_optimum_does_not_depend_on_amount():
    from dataclasses import replace

    s2, _ = replace(RULES, annual_amount_yen=RULES.annual_amount_yen * 3).optimum(D)
    assert np.array_equal(S_OPT, s2)
