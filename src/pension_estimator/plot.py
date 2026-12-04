from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from .model import MONTHS, SPEND, Investment, PensionRules, months_to_age_label

INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
MAN = 1e4  # 万円


def setup(font_family: str) -> None:
    # matplotlib only warns and falls back when a font is missing, which renders Japanese as tofu.
    font_manager.findfont(font_family, fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": font_family,
            "svg.fonttype": "path",
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def death_label(d_months: float) -> str:
    """Label of a fixed-death-age curve; the page quotes it, so both use this one formatter."""
    return f"死亡 {round(d_months / MONTHS, 2):g}歳"


def _save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.svg")
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)


def _break_at_jumps(x: np.ndarray, y: np.ndarray, min_jump: float) -> tuple[np.ndarray, np.ndarray]:
    """Insert NaN where y jumps so a line is not drawn across the discontinuity."""
    cut = np.flatnonzero(np.abs(np.diff(y)) > min_jump) + 1
    return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)


def rate(rules: PensionRules, out: Path) -> None:
    s = rules.feasible_starts()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhline(1, color=INK_2, lw=0.8, ls=":")
    early, late = s < rules.normal_m, s > rules.normal_m
    ax.plot(s[early] / MONTHS, rules.rate(s[early]), color=SERIES_2, lw=2, label="繰上げ（減額）")
    ax.plot(s[late] / MONTHS, rules.rate(s[late]), color=SERIES_1, lw=2, label="繰下げ（増額）")
    ax.plot([rules.normal_start_age], [1], "o", color=INK, ms=6, label=f"{rules.normal_start_age}歳（本来）")
    gap = ((rules.normal_m + 1) / MONTHS, (rules.normal_m + rules.min_deferral_months - 1) / MONTHS)
    ax.axvspan(*gap, color=GRID, alpha=0.8, lw=0)
    ax.annotate(
        f"{months_to_age_label(rules.normal_m + 1)}〜\n{months_to_age_label(rules.normal_m + rules.min_deferral_months - 1)}\nは選択不可",
        (sum(gap) / 2, 1.45),
        ha="center",
        fontsize=8,
        color=INK_2,
    )
    for a in (rules.earliest_start_age, rules.latest_start_age):
        r = float(rules.rate(a * MONTHS))
        ax.annotate(f"{r:.2f}", (a, r), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9, color=INK)
    ax.set_xlabel("受給開始年齢 s [歳]")
    ax.set_ylabel("増減率 r(s)")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, out, "fig_rate")


def total_vs_start(rules: PensionRules, out: Path, death_ages_m: list[float]) -> None:
    s = rules.feasible_starts()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    shades = plt.cm.Blues(np.linspace(0.4, 0.95, len(death_ages_m)))
    for d, c in zip(death_ages_m, shades):
        t = rules.total(s, d, SPEND) / MAN
        early, late = s <= rules.normal_m, s > rules.normal_m
        ax.plot(s[early] / MONTHS, t[early], color=c, lw=2)
        ax.plot(s[late] / MONTHS, t[late], color=c, lw=2)
        k = t.argmax()
        ax.plot(s[k] / MONTHS, t[k], "o", color=c, ms=8, mec="white", mew=1.5, zorder=3, clip_on=False)
        ax.annotate(
            death_label(d),
            (s[-1] / MONTHS, t[-1]),
            textcoords="offset points",
            xytext=(6, 2),
            va="bottom",
            fontsize=8,
            color=INK,
        )
    ax.set_xlim(rules.earliest_start_age, rules.latest_start_age + 2.8)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("受給開始年齢 s [歳]")
    ax.set_ylabel("受給総額 T(s, d) [万円]")
    ax.set_title("● は各死亡年齢での最大点", fontsize=9, color=INK_2, loc="left")
    _save(fig, out, "fig_total_vs_start")


def optimal_start(rules: PensionRules, out: Path, d: np.ndarray, s_opt: np.ndarray, jump_m: float) -> None:
    x, y = _break_at_jumps(d / MONTHS, s_opt / MONTHS, min_jump=1.5)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axhline(rules.normal_start_age, color=INK_2, lw=0.8, ls=":")
    ax.plot(x, y, color=SERIES_1, lw=2)
    j = jump_m / MONTHS
    lo = np.nanmax(s_opt[d < jump_m]) / MONTHS
    hi = np.nanmin(s_opt[d >= jump_m]) / MONTHS
    ax.plot([j, j], [lo, hi], color=SERIES_1, lw=1, ls="--")
    ax.annotate(
        f"死亡年齢 {months_to_age_label(jump_m)}で\n"
        f"{months_to_age_label(lo * MONTHS)} → {months_to_age_label(hi * MONTHS)} に跳ぶ",
        (j, (lo + hi) / 2),
        textcoords="offset points",
        xytext=(10, -14),
        va="top",
        fontsize=9,
        color=INK,
    )
    ax.annotate(
        f"早死に → {rules.earliest_start_age}歳開始",
        (d[0] / MONTHS + 1, rules.earliest_start_age),
        textcoords="offset points",
        xytext=(0, 6),
        fontsize=9,
        color=INK,
    )
    ax.annotate(
        f"長生き → {rules.latest_start_age}歳開始",
        (d[-1] / MONTHS, rules.latest_start_age),
        textcoords="offset points",
        xytext=(0, 6),
        ha="right",
        fontsize=9,
        color=INK,
    )
    ax.set_ylim(top=rules.latest_start_age + 1)
    ax.set_yticks(range(rules.earliest_start_age, rules.latest_start_age + 1))
    ax.set_xlabel("死亡年齢 d [歳]")
    ax.set_ylabel("最も得な受給開始年齢 s*(d) [歳]")
    _save(fig, out, "fig_optimal_start")


def optimal_start_by_return(
    rules: PensionRules, out: Path, d: np.ndarray, curves: list[tuple[str, np.ndarray]]
) -> None:
    """s*(d) for several return assumptions; the first curve is the headline one."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axhline(rules.normal_start_age, color=INK_2, lw=0.8, ls=":")
    shades = plt.cm.Greys(np.linspace(0.75, 0.4, len(curves) - 1))
    styles = [(SERIES_1, 3.0, "-")] + [(c, 1.2, "--") for c in shades]
    for k, ((label, s_opt), (color, lw, ls)) in reversed(list(enumerate(zip(curves, styles)))):
        x, y = _break_at_jumps(d / MONTHS, s_opt / MONTHS, min_jump=1.5)
        ax.plot(x, y, color=color, lw=lw, ls=ls)
        if k == 0:  # the headline curve is labelled inside the plot, clear of the end labels
            ax.annotate(
                label,
                (d[0] / MONTHS + 1, s_opt[0] / MONTHS),
                textcoords="offset points",
                xytext=(0, 7),
                fontsize=9,
                color=INK,
            )
        else:
            ax.annotate(
                label,
                (d[-1] / MONTHS, s_opt[-1] / MONTHS),
                textcoords="offset points",
                xytext=(4, 0),
                va="center",
                fontsize=8,
                color=INK,
            )
    ax.set_xlim(right=d[-1] / MONTHS + 9)
    ax.set_ylim(rules.earliest_start_age - 0.5, rules.latest_start_age + 1)
    ax.set_yticks(range(rules.earliest_start_age, rules.latest_start_age + 1))
    ax.set_xlabel("死亡年齢 d [歳]")
    ax.set_ylabel("最も得な受給開始年齢 s*(d) [歳]")
    _save(fig, out, "fig_invest_optimal_start")


def optimal_total(
    rules: PensionRules,
    out: Path,
    name: str,
    d: np.ndarray,
    t_opt: np.ndarray,
    fixed_starts: list[int],
    inv: Investment,
) -> None:
    invested = inv.grows
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for a in fixed_starts:
        t = rules.total(a * MONTHS, d, inv) / MAN
        ax.plot(d / MONTHS, t, color=INK_2, lw=1, ls="--")
        ax.annotate(
            f"{a}歳開始",
            (d[-1] / MONTHS, t[-1]),
            textcoords="offset points",
            xytext=(4, 0),
            va="center",
            fontsize=8,
            color=INK_2,
        )
    ax.plot(d / MONTHS, t_opt / MAN, color=SERIES_1, lw=2.5)
    ax.annotate(
        "最適開始 s*(d)",
        (d[-1] / MONTHS, t_opt[-1] / MAN),
        textcoords="offset points",
        xytext=(-6, 8),
        ha="right",
        va="bottom",
        fontsize=9,
        color=INK,
    )
    ax.set_xlim(rules.earliest_start_age, d[-1] / MONTHS + 4.5)
    ax.set_xlabel("死亡年齢 d [歳]")
    if invested:
        ax.set_yscale("log")
        ax.set_ylim(bottom=t_opt[t_opt > 0].min() / MAN * 0.8)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylabel("死亡時の運用残高（税引後）[万円]")
        ax.set_ylim(top=t_opt.max() / MAN * 4)
        sub = f"年利 {inv.annual_return:.2%}・税引後・対数軸"
    else:
        ax.set_ylim(bottom=0)
        ax.set_ylabel("最適開始での受給総額 T*(d) [万円]")
        sub = "そのまま使う（運用なし）"
    ax.set_title(
        f"年額 {rules.annual_amount_yen / MAN:.2f}万円（{rules.normal_start_age}歳開始時）、{sub}",
        fontsize=9,
        color=INK_2,
        loc="left",
    )
    _save(fig, out, name)
