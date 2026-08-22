"""Validated domain models shared by simulation and pricing code."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class OptionType(StrEnum):
    """Supported European payoff directions."""

    CALL = "call"
    PUT = "put"

    @classmethod
    def parse(cls, value: OptionType | str) -> OptionType:
        if isinstance(value, cls):
            return value
        try:
            return cls(value.lower())
        except (AttributeError, ValueError) as exc:
            raise ValueError("option_type must be 'call' or 'put'") from exc


def _require_finite(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True, slots=True)
class GBMParameters:
    """Risk-neutral geometric Brownian motion parameters."""

    spot: float
    rate: float
    volatility: float
    maturity: float
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        for name in ("spot", "rate", "volatility", "maturity", "dividend_yield"):
            _require_finite(name, getattr(self, name))
        if self.spot <= 0.0:
            raise ValueError("spot must be positive")
        if self.volatility < 0.0:
            raise ValueError("volatility must be non-negative")
        if self.maturity < 0.0:
            raise ValueError("maturity must be non-negative")


@dataclass(frozen=True, slots=True)
class EuropeanOption:
    """A cash-settled European call or put."""

    strike: float
    option_type: OptionType | str

    def __post_init__(self) -> None:
        _require_finite("strike", self.strike)
        if self.strike <= 0.0:
            raise ValueError("strike must be positive")
        object.__setattr__(self, "option_type", OptionType.parse(self.option_type))


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    """Price estimate and the sampling uncertainty supporting it."""

    price: float
    standard_error: float
    confidence_level: float
    confidence_low: float
    confidence_high: float
    simulated_paths: int
    effective_samples: int
    variance_reduction: str
    control_coefficient: float | None = None

    @property
    def confidence_interval(self) -> tuple[float, float]:
        return self.confidence_low, self.confidence_high
