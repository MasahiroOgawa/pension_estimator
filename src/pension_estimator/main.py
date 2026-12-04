"""Compute s*(d), T*(d) and build the static site: figures plus index.html.

Usage: pension-estimator <config.toml>
"""

import re
import sys
from pathlib import Path

import numpy as np

from . import plot
from .config import load
from .model import MONTHS, PensionRules, months_to_age_label

TABLE_DEATH_AGES = [65, 70, 75, 78, 80, 81, 83, 85, 88, 90, 95, 100]
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


def _discrete_jump(d: np.ndarray, s_opt: np.ndarray, normal_m: int) -> float:
    """First death age (months) whose discrete optimum is a deferred start."""
    late = np.flatnonzero(s_opt > normal_m)
    if len(late) == 0 or not np.any(s_opt[: late[0]] < normal_m):
        sys.exit("analysis.death_age_min/max must span the switch from early to deferred start")
    return float(d[late[0]])


def fixed_starts(rules: PensionRules) -> list[int]:
    """Start ages [years] shown as reference: earliest, normal, normal+5 (if allowed), latest."""
    feasible = set(rules.feasible_starts().tolist())
    ages = {rules.earliest_start_age, rules.normal_start_age, rules.normal_start_age + 5, rules.latest_start_age}
    return sorted(a for a in ages if a * MONTHS in feasible)


def _table_rows(rules: PensionRules, d: np.ndarray, s_opt: np.ndarray, t_opt: np.ndarray) -> str:
    rows = []
    for a in (a for a in TABLE_DEATH_AGES if a * MONTHS in d):
        i = int(np.flatnonzero(d == a * MONTHS)[0])
        t65 = rules.total(rules.normal_m, d[i])
        cells = [
            f"{a}歳",
            months_to_age_label(s_opt[i]),
            f"{t_opt[i] / 1e4:,.0f}",
            f"{t65 / 1e4:,.0f}",
            f"{(t_opt[i] - t65) / 1e4:+,.0f}",
        ]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(rows)


def page_values(rules: PensionRules, d: np.ndarray, s_opt: np.ndarray, t_opt: np.ndarray) -> dict[str, str]:
    """Every number the page quotes, so text, table and figures come from one computation."""
    n = rules.normal_m
    e, l = rules.early_reduction_per_month, rules.late_increase_per_month
    lo, hi = rules.corner_death_ages()
    jump = rules.jump_death_age()
    jump_disc = _discrete_jump(d, s_opt, n)
    i = int(np.flatnonzero(d == jump_disc)[0])
    mid = [a for a in fixed_starts(rules) if rules.normal_start_age < a < rules.latest_start_age]
    roles = {
        "Early": rules.earliest_start_age,
        "Mid": mid[0] if mid else rules.latest_start_age,
        "Late": rules.latest_start_age,
    }
    be = {k: rules.breakeven(a * MONTHS, n) for k, a in roles.items()}
    first_late = n + rules.min_deferral_months
    return {
        "NormalAge": str(rules.normal_start_age),
        "EarliestAge": str(rules.earliest_start_age),
        "LatestAge": str(rules.latest_start_age),
        "MidAge": str(roles["Mid"]),
        "NormalM": str(n),
        "EarliestM": str(rules.earliest_start_age * MONTHS),
        "LatestM": str(rules.latest_start_age * MONTHS),
        "LastEarlyLabel": months_to_age_label(n - 1),
        "FirstLateLabel": months_to_age_label(first_late),
        "MinDeferralMonths": str(rules.min_deferral_months),
        "DeferralGap": f"{months_to_age_label(n + 1)}〜{months_to_age_label(first_late - 1)}",
        "AnnualAmount": f"{rules.annual_amount_yen:,.0f}",
        "MonthlyAmount": f"{rules.monthly_yen:,.0f}",
        "EarlyRate": f"{e * 100:g}",
        "LateRate": f"{l * 100:g}",
        "RateMin": f"{float(rules.rate(rules.earliest_start_age * MONTHS)):.2f}",
        "RateMax": f"{float(rules.rate(rules.latest_start_age * MONTHS)):.2f}",
        "InvE": f"{1 / e:.0f}",
        "InvEY": f"{1 / e / MONTHS:.2f}",
        "InvL": f"{1 / l:.2f}",
        "InvLY": f"{1 / l / MONTHS:.2f}",
        "JumpX": f"{jump - n:.1f}",
        "JumpXY": f"{(jump - n) / MONTHS:.2f}",
        "JumpAge": f"{jump / MONTHS:.2f}",
        "JumpAgeLabel": months_to_age_label(jump),
        "JumpDiscLabel": months_to_age_label(jump_disc),
        "JumpFrom": months_to_age_label(s_opt[i - 1]),
        "JumpTo": months_to_age_label(s_opt[i]),
        "JumpFromCont": f"{rules.branch_optimum(jump, e) / MONTHS:.2f}",
        "JumpToCont": f"{rules.branch_optimum(jump, l) / MONTHS:.2f}",
        "CornerLo": f"{lo / MONTHS:.2f}",
        "CornerHi": f"{hi / MONTHS:.2f}",
        **{f"BE{k}": months_to_age_label(m) for k, m in be.items()},
        **{f"BE{k}Y": f"{m / MONTHS:.2f}" for k, m in be.items()},
        "OptimumTableRows": _table_rows(rules, d, s_opt, t_opt),
    }


def render(template: Path, values: dict[str, str], out: Path) -> None:
    html = template.read_text(encoding="utf-8")
    missing = sorted(set(PLACEHOLDER.findall(html)) - values.keys())
    if missing:
        sys.exit(f"{template}: no value for placeholders {missing}")
    out.write_text(PLACEHOLDER.sub(lambda m: values[m.group(1)], html), encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cfg = load(sys.argv[1])
    rules = cfg.rules
    print(f"rules: {rules}")

    d = np.arange(cfg.death_age_min * MONTHS, cfg.death_age_max * MONTHS + 1)
    s_opt, t_opt = rules.optimum(d)
    keep = ~np.isnan(s_opt)
    d, s_opt, t_opt = d[keep], s_opt[keep], t_opt[keep]
    jump_disc = _discrete_jump(d, s_opt, rules.normal_m)

    fig_dir = cfg.site_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot.setup(cfg.font_family)
    plot.rate(rules, fig_dir)
    plot.total_vs_start(
        rules, fig_dir, [75 * MONTHS, round(rules.jump_death_age()), 85 * MONTHS, 90 * MONTHS, 95 * MONTHS]
    )
    plot.optimal_start(rules, fig_dir, d, s_opt, jump_disc)
    plot.optimal_total(rules, fig_dir, d, t_opt, fixed_starts(rules))
    render(cfg.template, page_values(rules, d, s_opt, t_opt), cfg.site_dir / "index.html")

    print(f"jump: analytic {months_to_age_label(rules.jump_death_age())}, discrete {months_to_age_label(jump_disc)}")
    print(f"site: {cfg.site_dir / 'index.html'}")


if __name__ == "__main__":
    main()
