from pathlib import Path

import numpy as np
import pytest

from pension_estimator.config import load
from pension_estimator.model import MONTHS, SPEND, Investment

RULES = load(Path(__file__).parents[1] / "config/default.toml").rules
D = np.arange(61 * MONTHS, 100 * MONTHS + 1)
S_OPT, T_OPT = RULES.optimum(D, SPEND)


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
    totals = RULES.total(RULES.feasible_starts()[None, :], D[:, None], SPEND)
    # optimum() treats totals within a relative 1e-12 as ties and takes the earliest start.
    assert np.all(T_OPT >= totals.max(axis=1) * (1 - 1e-12))


def test_optimum_does_not_depend_on_amount():
    from dataclasses import replace

    s2, _ = replace(RULES, annual_amount_yen=RULES.annual_amount_yen * 3).optimum(D, SPEND)
    assert np.array_equal(S_OPT, s2)


def test_zero_return_reproduces_spending():
    s = RULES.feasible_starts()
    assert np.allclose(
        RULES.total(s[None, :], D[:, None], Investment(0.0, 0.3)), RULES.total(s[None, :], D[:, None], SPEND)
    )


def test_balance_factor_matches_month_by_month_compounding():
    inv = Investment(0.05, 0.0)
    q, n = inv.monthly_growth, 37
    assert inv.balance_factor(n) == pytest.approx(sum(q ** (n - k) for k in range(1, n + 1)))


def test_tax_applies_to_gain_only():
    inv = Investment(0.05, 0.2)
    n = 120
    gross = Investment(0.05, 0.0).balance_factor(n)
    assert inv.balance_factor(n) == pytest.approx(gross - 0.2 * (gross - n))


def test_chord_threshold_is_asymptotically_exact():
    r0, _ = RULES.earliest_always_optimal()
    assert r0 == pytest.approx(0.065, abs=5e-4)
    d_long = np.arange(61 * MONTHS, 300 * MONTHS)
    above, _ = RULES.optimum(d_long, Investment(r0 + 0.001, 0.0))
    below, _ = RULES.optimum(d_long, Investment(r0 - 0.001, 0.0))
    assert np.all(above == RULES.earliest_start_age * MONTHS)
    assert not np.all(below == RULES.earliest_start_age * MONTHS)


def test_neighbour_threshold_is_one_year_of_deferral():
    # With the default rules the steepest neighbour chord is the deferral gap: (1+R)^(m/12) = 1 + m*l.
    rate, s_from, s_to = RULES.deferral_never_pays()
    m = RULES.min_deferral_months
    assert (s_from, s_to) == (RULES.normal_m, RULES.normal_m + m)
    assert rate == pytest.approx((1 + m * RULES.late_increase_per_month) ** (MONTHS / m) - 1)


def test_high_return_makes_earliest_start_optimal_everywhere():
    s_opt, _ = RULES.optimum(D, Investment(0.17, 0.20315))
    assert np.all(s_opt == RULES.earliest_start_age * MONTHS)


def test_low_return_still_favours_deferral_for_long_lives():
    s_opt, _ = RULES.optimum(D, Investment(0.03, 0.20315))
    assert s_opt[0] == RULES.earliest_start_age * MONTHS
    assert s_opt[-1] > RULES.normal_m


def test_loss_is_not_taxed():
    n = 120
    assert Investment(-0.02, 0.20315).balance_factor(n) == pytest.approx(Investment(-0.02, 0.0).balance_factor(n))


def test_config_rejects_impossible_return(tmp_path):
    src = (Path(__file__).parents[1] / "config/default.toml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text(src.replace("annual_return = 0.1724", "annual_return = -1.0"), encoding="utf-8")
    with pytest.raises(ValueError, match="annual_return"):
        load(bad)


def test_config_rejects_distributing_fund(tmp_path):
    src = (Path(__file__).parents[1] / "config/default.toml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text(src.replace("pays_distributions = false", "pays_distributions = true"), encoding="utf-8")
    with pytest.raises(ValueError, match="distributions"):
        load(bad)


def test_annual_amount_keeps_the_official_basic_pension():
    cfg = load(Path(__file__).parents[1] / "config/default.toml")
    assert cfg.rules.annual_amount_yen == cfg.basic_annual_yen + MONTHS * cfg.employee_monthly_yen


@pytest.mark.parametrize(
    "old, new, error, match",
    [
        ("employee_monthly_yen = 96063", "employee_monthly_yen = nan", ValueError, "employee_monthly_yen"),
        ("basic_annual_yen = 847300", 'basic_annual_yen = "847300"', TypeError, "numbers"),
        ("basic_annual_yen = 847300", "basic_annual_yen = 847300\nannual_amount_yen = 847300", ValueError, "replaced"),
    ],
)
def test_config_rejects_bad_amount(tmp_path, old, new, error, match):
    src = (Path(__file__).parents[1] / "config/default.toml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text(src.replace(old, new), encoding="utf-8")
    with pytest.raises(error, match=match):
        load(bad)
