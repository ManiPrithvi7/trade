"""Layer D — NautilusTrader event-driven backtest.

Purpose: re-check a Layer B signal that already survived the vectorbt cost
model, this time with per-order latency, fill modelling and a real account
margining path. Layer B answers "is there edge"; Layer D answers "would I
actually have gotten those fills".

There is NO live gateway here. The engine is the backtest engine only.

Bar source is the local parquet cache, not a nautilus catalog, so the whole
pipeline reads from one place.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig  # noqa: E402
from nautilus_trader.backtest.models import (  # noqa: E402
    FillModel,
    LatencyModel,
    MakerTakerFeeModel,
)
from nautilus_trader.config import LoggingConfig  # noqa: E402
from nautilus_trader.model.currencies import USD  # noqa: E402
from nautilus_trader.model.data import Bar, BarType  # noqa: E402
from nautilus_trader.model.enums import (  # noqa: E402
    AccountType,
    OmsType,
    OrderSide,
)
from nautilus_trader.model.identifiers import InstrumentId, Symbol, TraderId, Venue  # noqa: E402
from nautilus_trader.model.instruments import CurrencyPair  # noqa: E402
from nautilus_trader.model.objects import Currency, Money, Price, Quantity  # noqa: E402
from nautilus_trader.trading.strategy import Strategy, StrategyConfig  # noqa: E402

from fxbot.data.costs import PairCosts  # noqa: E402

BACKTEST_VENUE = Venue("FXBT")
LOT_BASE_UNITS = 100_000
STARTING_BALANCE_USD = 100_000


def _currency(code: str) -> Currency:
    return Currency.from_str(code.upper())


class TargetPositionConfig(StrategyConfig):
    strategy_id: str = "SIGNAL-FOLLOW"
    instrument_id: str = "EUR/USD.FXBT"
    bar_type: str = "EUR/USD.FXBT-1-DAY-LAST-EXTERNAL"
    lots_per_unit: int = 1  # 1 target unit == 1 lot of base currency


class TargetPositionStrategy(Strategy):
    """Flips to the target exposure announced on the previous bar.

    `targets` maps bar ts_event (ns) -> desired position in lots. The lag is
    the caller's responsibility (see `backtest.engine`), which is exactly the
    point of re-running through nautilus: if the number only survives when the
    signal and the fill share a bar, it was lookahead.
    """

    def __init__(self, config: TargetPositionConfig, targets: dict[int, float]) -> None:
        super().__init__(config)
        self.targets = targets
        self.instrument_id = InstrumentId.from_str(config.instrument_id)
        self.bar_type = BarType.from_str(config.bar_type)
        self._lots = 0.0

    def on_start(self) -> None:
        self.subscribe_bars(self.bar_type)

    def on_bar(self, bar: Bar) -> None:
        target = self.targets.get(int(bar.ts_event))
        if target is None or not pd.notna(target) or target == self._lots:
            return
        delta = target - self._lots
        self._lots = target
        if abs(delta) < 1e-9:
            return
        side = OrderSide.BUY if delta > 0 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=side,
            quantity=Quantity.from_int(int(round(abs(delta) * LOT_BASE_UNITS))),
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.close_all_positions(self.instrument_id)


def build_engine(
    *, taker_fee: Decimal, latency_ms: int = 50, leverage: int = 30
) -> BacktestEngine:
    """An engine whose cost assumptions can be compared directly with the
    vectorbt ledger in `backtest.engine.run`.

    `taker_fee` is a per-side fraction of notional. Pass the value from
    `cost_for_nautilus` so both layers charge the same thing.
    """
    config = BacktestEngineConfig(
        trader_id=TraderId("BACKTEST-001"),
        logging=LoggingConfig(bypass_logging=True),
    )
    engine = BacktestEngine(config=config)
    engine.add_venue(
        venue=BACKTEST_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=USD,
        starting_balances=[Money(STARTING_BALANCE_USD, USD)],
        default_leverage=Decimal(leverage),
        fill_model=FillModel(prob_fill_on_limit=1.0, prob_slippage=0.0),
        fee_model=MakerTakerFeeModel(),
        latency_model=LatencyModel(base_latency_nanos=latency_ms * 1_000_000),
    )
    return engine


def cost_for_nautilus(costs: PairCosts, approx_price: float) -> Decimal:
    """Per-side cost fraction that reproduces the Layer B spread assumption.

    NOTE: nautilus only charges spread *correctly* when fed bid/ask bars, which
    TradingView does not provide (see README, Dukascopy). Folding the half-spread
    into the taker fee is a modelling shortcut, so the Layer D P&L is an upper
    bound on what you would actually have kept.
    """
    half_spread_frac = (costs.round_trip_spread_pct() / 2.0) / approx_price
    return Decimal(str(half_spread_frac + costs.commission_pct_per_side))


def make_instrument(
    base: Currency,
    quote: Currency,
    first: datetime,
    taker_fee: Decimal,
) -> CurrencyPair:
    """Instrument for base/quote. Precision follows the quote: JPY-quoted pairs
    print 3 decimals, everything else 5. Getting this wrong against the wrong
    quote silently rescales every P&L figure."""
    ts = int(first.replace(tzinfo=timezone.utc).timestamp() * 1e9)
    precision = 3 if quote.code == "JPY" else 5
    return CurrencyPair(
        instrument_id=InstrumentId(Symbol(f"{base.code}/{quote.code}"), BACKTEST_VENUE),
        raw_symbol=Symbol(f"{base.code}{quote.code}"),
        base_currency=base,
        quote_currency=quote,
        price_precision=precision,
        size_precision=0,
        price_increment=Price(10 ** -precision, precision),
        size_increment=Quantity.from_int(LOT_BASE_UNITS),
        lot_size=Quantity.from_int(LOT_BASE_UNITS),
        ts_event=ts,
        ts_init=ts,
        margin_init=Decimal("0.0333"),
        margin_maint=Decimal("0.0250"),
        maker_fee=Decimal("0"),
        taker_fee=taker_fee,
    )


def to_bars(bars: pd.DataFrame, bar_type: BarType, price_precision: int = 5) -> list[Bar]:
    out: list[Bar] = []
    has_volume = "volume" in bars.columns
    for ts, row in zip([int(pd.Timestamp(t).value) for t in bars.index], bars.itertuples(), strict=True):
        volume = getattr(row, "volume", None)
        out.append(
            Bar(
                bar_type=bar_type,
                open=Price(float(row.open), price_precision),
                high=Price(float(row.high), price_precision),
                low=Price(float(row.low), price_precision),
                close=Price(float(row.close), price_precision),
                volume=Quantity.from_int(int(volume))
                if has_volume and pd.notna(volume)
                else Quantity.from_int(0),
                ts_event=ts,
                ts_init=ts,
            )
        )
    return out


def _money(value: object) -> tuple[float, str] | None:
    """The positions report returns realised P&L as a string like '-1222 JPY',
    while order objects carry Money. Accept both, reject nothing silently."""
    if isinstance(value, str):
        amount, _, code = value.rpartition(" ")
        try:
            return float(amount), code.strip() or "USD"
        except ValueError:
            return None
    as_double = getattr(value, "as_double", None)
    if as_double is None:
        return None
    currency = getattr(getattr(value, "currency", None), "code", None)
    return float(as_double()), currency or "USD"


def convert_realized_pnl(
    positions: pd.DataFrame, quote_rate: pd.Series | None
) -> tuple[float | None, dict[str, float]]:
    """Realised P&L expressed in the account's USD, plus the raw per-currency sum.

    Nautilus leaves a USD base account untouched when a position settles in a
    currency it has no conversion path for, so the account report keeps reading
    the starting balance and `net_pnl_usd` comes out as a misleading 0.00. The
    positions report does carry the P&L in the quote currency, so it is
    convertible here by hand: `quote_rate` is the USD/<quote> daily series
    (quote units per USD) and each position is marked at the rate in force when
    it closed.

    Returns (pnl_usd or None if anything went unvalued, per-currency totals).
    """
    by_ccy: dict[str, float] = {}
    converted = 0.0
    missing: list[str] = []
    for _, row in positions.iterrows():
        parsed = _money(row.get("realized_pnl"))
        if parsed is None:
            missing.append("unparsed")
            continue
        amount, code = parsed
        by_ccy[code] = by_ccy.get(code, 0.0) + amount
        if code == "USD":
            converted += amount
        elif quote_rate is None or quote_rate.name != code:
            missing.append(code)
        else:
            stamp = row.get("ts_closed")
            if pd.isna(stamp):
                stamp = row.get("ts_last")
            ts = pd.Timestamp(stamp)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")  # nautilus stamps are ns since epoch, UTC
            px = float(quote_rate.asof(ts)) if pd.notna(ts) else float("nan")
            if not pd.notna(px) or px == 0:
                missing.append(code)
            else:
                converted += amount / px
    if missing:
        return None, by_ccy
    return converted, by_ccy


def run_nautilus_backtest(
    bars: pd.DataFrame,
    desired_lots: pd.Series,
    costs: PairCosts,
    *,
    base: str = "EUR",
    quote: str = "USD",
    lag: int = 1,
    quote_rate: pd.Series | None = None,
) -> dict[str, float]:
    """Realized P&L and cost totals from the nautilus report.

    `desired_lots` uses the same convention as Layer B: the position you *want*
    after reading this bar's close. The one-bar lag is applied here rather than
    trusting the caller, because a strategy that only works when the signal and
    the fill share a bar was never working.

    `base`/`quote` must match the bars you pass in. Feeding a JPY-quoted series
    into an EUR/USD instrument produced 1700% "returns" in testing.

    `quote_rate` is the USD/<quote> daily series for a non-USD quote — without it
    `net_pnl_usd` is None rather than a flattering zero. See
    `convert_realized_pnl`.
    """
    base_ccy, quote_ccy = _currency(base), _currency(quote)
    instrument_id = InstrumentId(Symbol(f"{base}/{quote}"), BACKTEST_VENUE)
    bar_type = BarType.from_str(f"{instrument_id}-1-DAY-LAST-EXTERNAL")
    approx_price = float(bars["close"].median())
    taker_fee = cost_for_nautilus(costs, approx_price)
    precision = 3 if quote == "JPY" else 5

    engine = build_engine(taker_fee=taker_fee)
    instrument = make_instrument(base_ccy, quote_ccy, bars.index[0].to_pydatetime(), taker_fee)
    engine.add_instrument(instrument)
    engine.add_data(to_bars(bars, bar_type, precision))

    held = desired_lots.astype(float).shift(lag).fillna(0.0)
    targets = {int(pd.Timestamp(idx).value): float(value) for idx, value in held.items()}
    strategy = TargetPositionStrategy(
        TargetPositionConfig(
            instrument_id=str(instrument.id),
            bar_type=str(bar_type),
        ),
        targets,
    )
    engine.add_strategy(strategy)
    engine.run()

    account_report = engine.trader.generate_account_report(BACKTEST_VENUE)
    fills = engine.trader.generate_order_fills_report()
    # Commission is denominated in the *quote* currency, so summing raw doubles
    # across JPY and USD orders is meaningless. Keep them grouped, and take the
    # performance number from the USD base account, which nautilus converts.
    commissions_by_ccy: dict[str, float] = {}
    for order in engine.cache.orders():
        for commission in order.commissions():
            code = str(commission.currency)
            commissions_by_ccy[code] = commissions_by_ccy.get(code, 0.0) + float(
                commission.as_double()
            )
    final_total = (
        float(account_report["total"].iloc[-1]) if len(account_report) else float("nan")
    )
    positions_report = engine.trader.generate_positions_report()
    converted_pnl, pnl_by_ccy = convert_realized_pnl(
        positions_report, quote_rate if quote != "USD" else None
    )
    account_pnl = final_total - STARTING_BALANCE_USD

    result = {
        "final_balance_usd": final_total,
        # For a USD-quoted pair the account report is authoritative. For any
        # other quote it never moved, so reporting its delta would be reporting
        # zero, which is an engine artefact rather than a result.
        "net_pnl_usd": account_pnl if quote == "USD" else converted_pnl,
        "pnl_source": (
            "account"
            if quote == "USD"
            else ("converted_positions" if converted_pnl is not None else "unavailable")
        ),
        "pnl_by_currency": pnl_by_ccy,
        "orders": int(len(engine.cache.orders())),
        "fills": int(len(fills)),
        "commissions_by_currency": commissions_by_ccy,
    }
    engine.dispose()
    return result
