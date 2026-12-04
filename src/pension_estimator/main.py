"""Compute s*(d), T*(d) and build the static site: figures plus index.html.

Usage: pension-estimator <config.toml>
"""

import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import plot
from .config import Config, load
from .model import MONTHS, SPEND, Investment, PensionRules, months_to_age_label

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


def mid_age(rules: PensionRules) -> int:
    """A deferred start between normal and latest, used as the middle comparison point."""
    mid = [a for a in fixed_starts(rules) if rules.normal_start_age < a < rules.latest_start_age]
    return mid[0] if mid else rules.latest_start_age


def _table_rows(cfg: Config, d: np.ndarray, s_opt: np.ndarray, t_opt: np.ndarray) -> str:
    rules = cfg.rules
    rows = []
    for a in (a for a in cfg.table_death_ages if a * MONTHS in d):
        i = int(np.flatnonzero(d == a * MONTHS)[0])
        t65 = rules.total(rules.normal_m, d[i], SPEND)
        cells = [
            f"{a}歳",
            months_to_age_label(s_opt[i]),
            f"{t_opt[i] / 1e4:,.0f}",
            f"{t65 / 1e4:,.0f}",
            f"{(t_opt[i] - t65) / 1e4:+,.0f}",
        ]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(rows)


def page_values(cfg: Config, d: np.ndarray, s_opt: np.ndarray, t_opt: np.ndarray) -> dict[str, str]:
    """Every number the page quotes, so text, table and figures come from one computation."""
    rules = cfg.rules
    n = rules.normal_m
    e, l = rules.early_reduction_per_month, rules.late_increase_per_month
    lo, hi = rules.corner_death_ages()
    jump = rules.jump_death_age()
    jump_disc = _discrete_jump(d, s_opt, n)
    i = int(np.flatnonzero(d == jump_disc)[0])
    roles = {"Early": rules.earliest_start_age, "Mid": mid_age(rules), "Late": rules.latest_start_age}
    be = {k: rules.breakeven(a * MONTHS, n) for k, a in roles.items()}
    first_late = n + rules.min_deferral_months
    return {
        "NormalAge": str(rules.normal_start_age),
        "EarliestAge": str(rules.earliest_start_age),
        "LatestAge": str(rules.latest_start_age),
        "MidAge": str(mid_age(rules)),
        "NormalM": str(n),
        "EarliestM": str(rules.earliest_start_age * MONTHS),
        "LatestM": str(rules.latest_start_age * MONTHS),
        "LastEarlyLabel": months_to_age_label(n - 1),
        "FirstLateLabel": months_to_age_label(first_late),
        "MinDeferralMonths": str(rules.min_deferral_months),
        "DeferralGap": f"{months_to_age_label(n + 1)}〜{months_to_age_label(first_late - 1)}",
        "AnnualAmount": f"{rules.annual_amount_yen:,.0f}",
        "Profile": cfg.profile,
        "BasicMonthly": f"{cfg.basic_monthly_yen:,.0f}",
        "BasicAnnual": f"{cfg.basic_monthly_yen * MONTHS:,.0f}",
        "EmployeeMonthly": f"{cfg.employee_monthly_yen:,.0f}",
        "EmployeeAnnual": f"{cfg.employee_monthly_yen * MONTHS:,.0f}",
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
        "JumpCurveLabel": plot.death_label(round(jump)),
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
        "OptimumTableRows": _table_rows(cfg, d, s_opt, t_opt),
    }


def _crossing_label(cfg: Config, c: float | None) -> str:
    return months_to_age_label(c) if c is not None else f"{cfg.crossing_horizon_age}歳まで追いつかない"


def _return_label(r: float) -> str:
    return f"{r * 100:g}%"


def _row(cells: list[str], tag: str = "td") -> str:
    return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"


def _pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}"


def _search_ceiling(cfg: Config) -> float:
    # At least the configured return, so a verdict drawn from the configured optimum can never
    # meet a "not found" threshold.
    return max(cfg.threshold_search_max_return, cfg.investment.annual_return)


def _finite_threshold(cfg: Config, inv: Investment, d: np.ndarray) -> float | None:
    """Smallest annual return at which the earliest start is optimal for every d, by bisection.

    None when even the search ceiling (_search_ceiling) does not make it optimal everywhere.
    """
    earliest = cfg.rules.earliest_start_age * MONTHS

    def always_earliest(r: float) -> bool:
        return bool(np.all(cfg.rules.optimum(d, replace(inv, annual_return=r))[0] == earliest))

    lo, hi = 0.0, _search_ceiling(cfg)
    if not always_earliest(hi):
        return None
    if always_earliest(lo):
        return lo
    while hi - lo > cfg.threshold_tolerance:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if always_earliest(mid) else (mid, hi)
    return hi


def _threshold_text(cfg: Config, threshold: float | None) -> str:
    if threshold is None:
        return f"見つからない（年率 {_pct(_search_ceiling(cfg))}% まで探索）"
    return f"{_pct(threshold)}%"


def _start_summary(rules: PensionRules, s_opt: np.ndarray) -> str:
    lo, hi = np.nanmin(s_opt), np.nanmax(s_opt)
    if lo == hi == rules.earliest_start_age * MONTHS:
        return f"どの死亡年齢でも <b>{rules.earliest_start_age}歳</b>（最も早い繰上げ）が最適"
    return f"最適開始年齢は死亡年齢に応じて {months_to_age_label(lo)}〜{months_to_age_label(hi)} の範囲"


def _invest_texts(cfg: Config, s_inv: np.ndarray, threshold: float | None) -> dict[str, str]:
    """Sentences whose truth depends on whether the configured return makes the earliest start always optimal.

    The branch is the optimum actually computed for the configured return; the threshold it is
    compared with is the bisection result, which is consistent with it by construction.
    """
    rules, inv = cfg.rules, cfg.investment
    e = rules.earliest_start_age
    if np.all(s_inv == e * MONTHS):
        return {
            "InvestReason": "繰下げで年金額が増える効果より、早く受け取って運用に回す複利の効果の方が大きいためです"
            "（境目の利回りは 2.4 節）。",
            "InvestStartCaption": f"すべての寿命で{e}歳開始が最適です。",
            "InvestTotalCaption": f"早く始めた線ほど上にあり、どの寿命でも{e}歳開始が最大です。",
            "InvestThresholdVerdict": f"{cfg.fund}の実績 {_pct(inv.annual_return)}% はこの値以上なので、"
            f"図3の青線は{e}歳で一定です。",
        }
    return {
        "InvestReason": "運用益が繰下げの増額を上回るのは寿命が短い場合で、長生きするほど繰下げが得になります。",
        "InvestStartCaption": "寿命に応じて最適開始年齢が変わります。",
        "InvestTotalCaption": "青線はすべての破線の上側の包絡線です。",
        "InvestThresholdVerdict": f"設定した利回り {_pct(inv.annual_return)}% "
        f"{'では' if threshold is None else 'はこの値に届かないため、'}図3の青線は寿命に応じて変わります。",
    }


def invest_values(cfg: Config, d: np.ndarray, t_spend: np.ndarray) -> dict[str, str]:
    """Numbers and tables of the scenario where every payment is invested (doc section 1.2)."""
    rules, inv = cfg.rules, cfg.investment
    s_inv, t_inv = rules.optimum(d, inv)
    starts = fixed_starts(rules)
    head = _row(
        ["死亡年齢", "最適開始", "最適での残高"] + [f"{a}歳開始" for a in starts] + ["運用なしの最大"],
        "th",
    )
    idx = [int(np.flatnonzero(d == a * MONTHS)[0]) for a in cfg.table_death_ages if a * MONTHS in d]
    rows = [
        _row(
            [f"{d[i] // MONTHS}歳", months_to_age_label(s_inv[i]), f"{t_inv[i] / 1e4:,.0f}"]
            + [f"{rules.total(b * MONTHS, d[i], inv) / 1e4:,.0f}" for b in starts]
            + [f"{t_spend[i] / 1e4:,.0f}"]
        )
        for i in idx
    ]
    d_long = np.arange(d[0], cfg.crossing_horizon_age * MONTHS + 1)
    n = rules.normal_m
    pairs = {
        "Early": (rules.earliest_start_age * MONTHS, n),
        "Mid": (n, mid_age(rules) * MONTHS),
        "Late": (n, rules.latest_start_age * MONTHS),
    }
    crossings = {
        f"InvBE{k}": _crossing_label(cfg, rules.crossing(s1, s2, d_long, inv)) for k, (s1, s2) in pairs.items()
    }
    finite = _finite_threshold(cfg, inv, d)
    finite_no_tax = _finite_threshold(cfg, replace(inv, capital_gains_tax_rate=0.0), d)
    neighbour, nb_from, nb_to = rules.deferral_never_pays()
    chord, chord_to = rules.earliest_always_optimal()
    return {
        "FundName": cfg.fund,
        "ReturnPct": _pct(inv.annual_return),
        "ReturnAsOf": cfg.return_as_of,
        "ReturnSourceUrl": cfg.return_source_url,
        "TaxPct": _pct(inv.capital_gains_tax_rate, 3),
        "MonthlyGrowthPct": _pct(inv.monthly_growth - 1, 3),
        "ChordThresholdPct": _pct(chord),
        "ChordFrom": months_to_age_label(rules.earliest_start_age * MONTHS),
        "ChordTo": months_to_age_label(chord_to),
        "TaxBreakdown": cfg.capital_gains_tax_breakdown,
        "NeighbourThresholdPct": _pct(neighbour),
        "NeighbourFrom": months_to_age_label(nb_from),
        "NeighbourTo": months_to_age_label(nb_to),
        "FiniteThreshold": _threshold_text(cfg, finite),
        "FiniteThresholdClause": (
            f"その境目は {_pct(finite)}% です" if finite is not None else f"境目は{_threshold_text(cfg, None)}です"
        ),
        "InvestAxisNote": "縦軸は対数です。" if inv.grows else "",
        "ReturnSourceName": cfg.return_source_name,
        "FundOfficialUrl": cfg.fund_official_url,
        "FundManager": cfg.fund_manager,
        "FiniteThresholdNoTax": _threshold_text(cfg, finite_no_tax),
        "DeathAgeFirst": months_to_age_label(d[0]),
        "DeathAgeMax": str(cfg.death_age_max),
        "InvestStartSummary": _start_summary(rules, s_inv),
        "InvestMaxBalance": f"{t_inv[-1] / 1e8:,.1f}",
        "SpendMaxTotal": f"{t_spend[-1] / 1e8:,.2f}",
        "SensitivityList": "、".join(_return_label(r) for r in cfg.sensitivity_annual_returns),
        **crossings,
        **_invest_texts(cfg, s_inv, finite),
        "InvestTableHead": head,
        "InvestTableRows": "\n".join(rows),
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
    print(f"investment: {cfg.fund}, {cfg.investment} (return as of {cfg.return_as_of})")

    d = np.arange(cfg.death_age_min * MONTHS, cfg.death_age_max * MONTHS + 1)
    s_opt, t_opt = rules.optimum(d, SPEND)
    keep = ~np.isnan(s_opt)
    d, s_opt, t_opt = d[keep], s_opt[keep], t_opt[keep]
    jump_disc = _discrete_jump(d, s_opt, rules.normal_m)

    fig_dir = cfg.site_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot.setup(cfg.font_family)
    plot.rate(rules, fig_dir)
    examples = sorted({a * MONTHS for a in cfg.example_death_ages} | {round(rules.jump_death_age())})
    plot.total_vs_start(rules, fig_dir, examples)
    plot.optimal_start(rules, fig_dir, d, s_opt, jump_disc)
    plot.optimal_total(rules, fig_dir, "fig_optimal_total", d, t_opt, fixed_starts(rules), SPEND)

    s_inv, t_inv = rules.optimum(d, cfg.investment)
    curves = [(f"{cfg.investment.annual_return:.2%}（{cfg.fund_short}）", s_inv)]
    curves += [
        (f"年利 {_return_label(r)}", rules.optimum(d, replace(cfg.investment, annual_return=r))[0])
        for r in cfg.sensitivity_annual_returns
    ]
    curves.append(("運用しない", s_opt))
    plot.optimal_start_by_return(rules, fig_dir, d, curves)
    plot.optimal_total(rules, fig_dir, "fig_invest_optimal_total", d, t_inv, fixed_starts(rules), cfg.investment)

    values = page_values(cfg, d, s_opt, t_opt) | invest_values(cfg, d, t_opt)
    render(cfg.template, values, cfg.site_dir / "index.html")

    print(f"jump: analytic {months_to_age_label(rules.jump_death_age())}, discrete {months_to_age_label(jump_disc)}")
    print(f"site: {cfg.site_dir / 'index.html'}")


if __name__ == "__main__":
    main()
