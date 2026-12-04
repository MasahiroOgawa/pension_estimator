import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .model import MONTHS, Investment, PensionRules


@dataclass(frozen=True)
class Config:
    rules: PensionRules
    profile: str
    basic_annual_yen: float
    employee_monthly_yen: float
    investment: Investment
    fund: str
    fund_short: str
    return_as_of: str
    return_source_url: str
    return_source_name: str
    fund_official_url: str
    fund_manager: str
    sensitivity_annual_returns: list[float]
    capital_gains_tax_breakdown: str
    death_age_min: int
    death_age_max: int
    table_death_ages: list[int]
    example_death_ages: list[int]
    crossing_horizon_age: int
    threshold_search_max_return: float
    threshold_tolerance: float
    site_dir: Path
    template: Path
    font_family: str


def load(path: str | Path) -> Config:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    inv = raw["investment"]
    pension = dict(raw["pension"])
    if "annual_amount_yen" in pension:
        raise ValueError(
            f"{path}: pension.annual_amount_yen is replaced by profile, basic_annual_yen and employee_monthly_yen"
        )
    profile = pension.pop("profile")
    basic, employee = pension.pop("basic_annual_yen"), pension.pop("employee_monthly_yen")
    if not (isinstance(basic, int | float) and isinstance(employee, int | float)):
        raise TypeError(f"{path}: pension.basic_annual_yen and pension.employee_monthly_yen must be numbers")
    if not (math.isfinite(basic) and math.isfinite(employee) and basic > 0 and employee >= 0):
        raise ValueError(f"{path}: pension.basic_annual_yen must be > 0 and pension.employee_monthly_yen >= 0")
    for key, r in [("annual_return", inv["annual_return"])] + [
        ("sensitivity_annual_returns", r) for r in inv["sensitivity_annual_returns"]
    ]:
        if r <= -1:
            raise ValueError(f"{path}: investment.{key} = {r} must be greater than -1 (a -100% return)")
    if inv["pays_distributions"]:
        raise ValueError(f"{path}: the model taxes gains only at sale, so it needs a fund without distributions")
    if not 0 <= inv["capital_gains_tax_rate"] < 1:
        raise ValueError(f"{path}: investment.capital_gains_tax_rate must be in [0, 1)")
    return Config(
        rules=PensionRules(annual_amount_yen=basic + MONTHS * employee, **pension),
        profile=profile,
        basic_annual_yen=basic,
        employee_monthly_yen=employee,
        investment=Investment(inv["annual_return"], inv["capital_gains_tax_rate"]),
        fund=inv["fund"],
        fund_short=inv["fund_short"],
        return_as_of=inv["return_as_of"],
        return_source_url=inv["return_source_url"],
        return_source_name=inv["return_source_name"],
        fund_official_url=inv["fund_official_url"],
        fund_manager=inv["fund_manager"],
        sensitivity_annual_returns=inv["sensitivity_annual_returns"],
        capital_gains_tax_breakdown=inv["capital_gains_tax_breakdown"],
        death_age_min=raw["analysis"]["death_age_min"],
        death_age_max=raw["analysis"]["death_age_max"],
        table_death_ages=raw["analysis"]["table_death_ages"],
        example_death_ages=raw["analysis"]["example_death_ages"],
        crossing_horizon_age=raw["analysis"]["crossing_horizon_age"],
        threshold_search_max_return=raw["analysis"]["threshold_search_max_return"],
        threshold_tolerance=raw["analysis"]["threshold_tolerance"],
        site_dir=Path(raw["output"]["site_dir"]),
        template=Path(raw["output"]["template"]),
        font_family=raw["plot"]["font_family"],
    )
