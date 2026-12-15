"""Transaction-cost model for spot FX.

A backtest that ignores spread and swap on a leveraged FX pair is not a
backtest, it is a fantasy. Every number here is a placeholder that MUST be
replaced with the fill you would actually get. Defaults are deliberately
pessimistic (retail CFD, not interbank).

Swap is carried as an annualised cost/benefit in basis points of notional,
applied per calendar day held, which is how a rollover credit/debit behaves.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PairCosts:
    symbol: str
    pip_size: float
    # Full quoted spread, not half-spread. Entry+exit each pay half.
    spread_pips: float
    # Annualised, signed. Positive = cost for that side.
    swap_long_bps_pa: float = 0.0
    swap_short_bps_pa: float = 0.0
    commission_pct_per_side: float = 0.0

    def round_trip_spread_pct(self) -> float:
        """Spread as a fraction of price, paid once per round trip."""
        return self.spread_pips * self.pip_size

    def swap_pct(self, days_held: float, side: int) -> float:
        bps_pa = self.swap_long_bps_pa if side >= 0 else self.swap_short_bps_pa
        return bps_pa / 10_000.0 * days_held / 365.0

    def total_cost_pct(self, days_held: float, side: int) -> float:
        return (
            self.round_trip_spread_pct()
            + self.swap_pct(days_held, side)
            + 2.0 * self.commission_pct_per_side
        )


# NOTE: prices differ per pair, so spread is expressed in *price units*
# (pip_size * spread_pips) and treated as a fraction of notional. For a pair
# quoted near 1.0 this is numerically the same as a fraction of price; for
# USDINR it is not, so `as_fraction_of` is provided.
DEFAULT_PAIRS: dict[str, PairCosts] = {
    "EURUSD": PairCosts(
        symbol="EURUSD", pip_size=0.0001, spread_pips=1.0,
        swap_long_bps_pa=250.0, swap_short_bps_pa=250.0,
    ),
    "GBPUSD": PairCosts(
        symbol="GBPUSD", pip_size=0.0001, spread_pips=1.5,
        swap_long_bps_pa=300.0, swap_short_bps_pa=300.0,
    ),
    "USDJPY": PairCosts(
        symbol="USDJPY", pip_size=0.01, spread_pips=1.2,
        swap_long_bps_pa=100.0, swap_short_bps_pa=650.0,
    ),
    "USDINR": PairCosts(
        symbol="USDINR", pip_size=0.01, spread_pips=3.0,
        swap_long_bps_pa=200.0, swap_short_bps_pa=600.0,
    ),
}


def pip_size_for(symbol: str) -> float:
    """0.01 for JPY-quoted pairs, 0.0001 otherwise.

    Getting this wrong silently makes costs vanish: a 1.5-pip spread charged on
    EURJPY (~170) with a 0.0001 pip is ~1e-6 of notional instead of ~1e-4, so a
    strategy that loses money reads as profitable.
    """
    upper = symbol.upper()
    return 0.01 if upper.endswith("JPY") else 0.0001


def default_costs(symbol: str) -> PairCosts:
    """Fallback for a pair not listed above — pessimistic, but dimensionally
    correct. Still a guess; replace it with real fills."""
    return PairCosts(
        symbol=symbol,
        pip_size=pip_size_for(symbol),
        spread_pips=2.0,
        swap_long_bps_pa=300.0,
        swap_short_bps_pa=300.0,
    )


def as_fraction_of(spread_price: float, price: float) -> float:
    """Convert an absolute spread (in price units) to a fraction of notional."""
    return spread_price / price


def cost_pct_for(
    costs: PairCosts, days_held: float, side: int, price: float
) -> float:
    """Total round-trip cost as a fraction of notional, at the given price.

    Use this instead of `total_cost_pct` for any pair not quoted near 1.0.
    """
    spread_frac = as_fraction_of(costs.round_trip_spread_pct(), price)
    return spread_frac + costs.swap_pct(days_held, side) + 2.0 * costs.commission_pct_per_side
