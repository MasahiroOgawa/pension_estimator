import tomllib
from dataclasses import dataclass
from pathlib import Path

from .model import PensionRules


@dataclass(frozen=True)
class Config:
    rules: PensionRules
    death_age_min: int
    death_age_max: int
    site_dir: Path
    template: Path
    font_family: str


def load(path: str | Path) -> Config:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return Config(
        rules=PensionRules(**raw["pension"]),
        death_age_min=raw["analysis"]["death_age_min"],
        death_age_max=raw["analysis"]["death_age_max"],
        site_dir=Path(raw["output"]["site_dir"]),
        template=Path(raw["output"]["template"]),
        font_family=raw["plot"]["font_family"],
    )
