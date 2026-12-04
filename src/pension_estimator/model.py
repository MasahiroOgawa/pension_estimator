"""Lifetime pension total as a function of start age and death age.

All ages are integer months (age 65 = 780) so that the monthly
繰上げ/繰下げ rates and the monthly payment schedule are exact.
"""

from dataclasses import dataclass

import numpy as np

MONTHS = 12


@dataclass(frozen=True)
class Investment:
    """What happens to each monthly payment: kept as cash (annual_return=0) or invested.

    Payments go into an accumulating fund the month they arrive and the whole balance
    is sold at death; tax applies to the gain at that sale only.
    """

    annual_return: float = 0.0
    capital_gains_tax_rate: float = 0.0

    @property
    def grows(self) -> bool:
        """Whether payments earn a return; a zero return is numerically the same as spending."""
        return self.annual_return != 0

    @property
    def monthly_growth(self) -> float:
        return (1 + self.annual_return) ** (1 / MONTHS)

    def balance_factor(self, n: np.ndarray) -> np.ndarray:
        """After-tax balance after n monthly payments of 1 yen (doc eqs. eq:gross and eq:net)."""
        n = np.maximum(np.asarray(n, dtype=float), 0)
        q = self.monthly_growth
        gross = n if q == 1 else (q**n - 1) / (q - 1)
        # Only a gain is taxed; a loss on sale gets no refund.
        return gross - self.capital_gains_tax_rate * np.maximum(gross - n, 0)


SPEND = Investment()


@dataclass(frozen=True)
class PensionRules:
    annual_amount_yen: float
    normal_start_age: int
    early_reduction_per_month: float
    late_increase_per_month: float
    earliest_start_age: int
    latest_start_age: int
    min_deferral_months: int

    @property
    def normal_m(self) -> int:
        return self.normal_start_age * MONTHS

    @property
    def monthly_yen(self) -> float:
        return self.annual_amount_yen / MONTHS

    def feasible_starts(self) -> np.ndarray:
        """Start ages in months that the law allows.

        Deferral shorter than ``min_deferral_months`` is not possible, so ages
        65y1m .. 65y11m are excluded.
        """
        n = self.normal_m
        early = np.arange(self.earliest_start_age * MONTHS, n)
        late = np.arange(n + self.min_deferral_months, self.latest_start_age * MONTHS + 1)
        return np.concatenate([early, [n], late])

    def rate(self, s: np.ndarray) -> np.ndarray:
        """Adjustment factor r(s) applied to the age-65 amount."""
        s = np.asarray(s, dtype=float)
        dm = s - self.normal_m
        return np.where(dm < 0, 1 + self.early_reduction_per_month * dm, 1 + self.late_increase_per_month * dm)

    def total(self, s: np.ndarray, d: np.ndarray, inv: Investment) -> np.ndarray:
        """Value at death [yen] of the payments for the months from s up to death d."""
        s, d = np.asarray(s, dtype=float), np.asarray(d, dtype=float)
        return self.monthly_yen * self.rate(s) * inv.balance_factor(d - s)

    def optimum(self, d: np.ndarray, inv: Investment) -> tuple[np.ndarray, np.ndarray]:
        """Best start age s*(d) [months] and the total T*(d) it yields.

        Ties go to the earliest start. Where nothing can be received
        (d <= earliest start) s* is NaN.
        """
        s = self.feasible_starts()
        d = np.asarray(d, dtype=float)
        t = self.total(s[None, :], d[:, None], inv)
        # When the stationary point falls on a half month, two adjacent months pay
        # exactly the same; a relative tolerance keeps float rounding from picking one.
        idx = (t >= t.max(axis=1, keepdims=True) * (1 - 1e-12)).argmax(axis=1)
        best_t = t[np.arange(len(d)), idx]
        best_s = np.where(best_t > 0, s[idx].astype(float), np.nan)
        return best_s, best_t

    def breakeven(self, s1: float, s2: float) -> float:
        """Death age [months] at which starting at s1 and at s2 pay the same total."""
        r1, r2 = self.rate(s1), self.rate(s2)
        return float((r2 * s2 - r1 * s1) / (r2 - r1))

    def crossing(self, s1: float, s2: float, d: np.ndarray, inv: Investment) -> float | None:
        """First death age [months] in d from which starting at s2 > s1 is worth at least s1, or None."""
        t1, t2 = self.total(s1, d, inv), self.total(s2, d, inv)
        later_wins = np.flatnonzero((t2 >= t1) & (d > s2))
        return float(d[later_wins[0]]) if len(later_wins) else None

    def earliest_always_optimal(self) -> tuple[float, int]:
        """Annual return above which the earliest start maximises the untaxed balance at every death age,
        and the start (months) whose chord from the earliest start is the steepest and sets it.

        Equivalent to ln q >= max_s [ln r(s) - ln r(s_0)] / (s - s_0), the steepest chord of
        ln r from the earliest start s_0 (doc eq. "chord").
        """
        s = self.feasible_starts()
        log_r = np.log(self.rate(s))
        chord = (log_r[1:] - log_r[0]) / (s[1:] - s[0])
        j = int(chord.argmax())
        return float(np.exp(MONTHS * chord[j]) - 1), int(s[j + 1])

    def deferral_never_pays(self) -> tuple[float, int, int]:
        """Annual return above which every later start loses to every earlier one, and the
        neighbouring pair of starts (months) whose chord of ln r is the steepest and sets it."""
        s = self.feasible_starts()
        log_r = np.log(self.rate(s))
        slopes = np.diff(log_r) / np.diff(s)
        j = int(slopes.argmax())
        return float(np.exp(MONTHS * slopes[j]) - 1), int(s[j]), int(s[j + 1])

    # Closed-form results of the continuous relaxation (doc section "解析解").

    def branch_optimum(self, d: float, per_month: float) -> float:
        """Interior stationary point (d + N - 1/k) / 2 of one branch."""
        return (d + self.normal_m - 1 / per_month) / 2

    def jump_death_age(self) -> float:
        """Death age where the early and late branch optima pay equally: N + 1/sqrt(e*l)."""
        return self.normal_m + 1 / np.sqrt(self.early_reduction_per_month * self.late_increase_per_month)

    def corner_death_ages(self) -> tuple[float, float]:
        """Death ages below which s*=earliest and above which s*=latest."""
        e, l, n = self.early_reduction_per_month, self.late_increase_per_month, self.normal_m
        lo = 2 * self.earliest_start_age * MONTHS - n + 1 / e
        hi = 2 * self.latest_start_age * MONTHS - n + 1 / l
        return lo, hi


def months_to_age_label(m: float) -> str:
    y, mo = divmod(int(round(m)), MONTHS)
    return f"{y}歳{mo}ヶ月"
