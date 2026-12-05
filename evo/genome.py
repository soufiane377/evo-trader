"""An agent's DNA: playbook text + a few numeric genes + inherited lessons + its track record."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

MAX_LESSONS = 8
MAX_SCORES = 12


def param_ranges(cfg: dict) -> dict:
    return {
        "max_risk_pct": (0.25, float(cfg["max_risk_pct_cap"]), float),
        "decide_every": (1, 12, int),
        "lookback": (20, 80, int),
    }


def clamp_params(p: dict, cfg: dict, fallback: dict | None = None) -> dict:
    fallback = fallback or {"max_risk_pct": 1.0, "decide_every": 4, "lookback": 40}
    out = {}
    for k, (lo, hi, typ) in param_ranges(cfg).items():
        try:
            v = typ(float(p.get(k, fallback[k])))
        except (TypeError, ValueError):
            v = typ(fallback[k])
        out[k] = round(min(max(v, lo), hi), 2) if typ is float else min(max(v, lo), hi)
    return out


@dataclass
class Genome:
    id: str
    born: int                       # generation it was born in
    name: str
    playbook: str
    params: dict
    origin: str = "founder"         # founder / mutation / crossover / wildcard
    parents: list = field(default_factory=list)
    change_note: str = ""
    lessons: list = field(default_factory=list)
    scores: list = field(default_factory=list)   # fitness of every season it lived
    last: dict = field(default_factory=dict)     # metrics of its latest season
    parent_score: float | None = None            # parents' selection score at birth
    family: str = ""                             # id of the founder/wildcard this line descends from

    @property
    def selection_score(self) -> float:
        """Mean fitness over all seasons, shrunk toward 0 so one lucky season isn't enough."""
        if not self.scores:
            return float("-inf")
        n = len(self.scores)
        return sum(self.scores) / n * n / (n + 1)

    def add_lessons(self, new: list[str]) -> None:
        for s in new:
            s = str(s).strip()[:220]
            if s and s not in self.lessons:
                self.lessons.append(s)
        self.lessons = self.lessons[-MAX_LESSONS:]

    def add_score(self, f: float) -> None:
        self.scores.append(round(float(f), 3))
        self.scores = self.scores[-MAX_SCORES:]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Genome":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
