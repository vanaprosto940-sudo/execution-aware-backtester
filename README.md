# ExecutionAwareBacktester — Institutional-Grade Event-Driven Backtester

> **Author:** Ivan Belous  
> **License:** MIT  
> **Python:** 3.11+

---

## Problem

Most backtesters assume frictionless markets: zero slippage, zero market impact, instantaneous fills. This leads to **overstated performance** and strategies that fail in production.

**ExecutionAwareBacktester** closes this gap by modeling:
- **Permanent & temporary market impact** (Almgren-Chriss model)
- **Dynamic, regime-dependent slippage** (volume/volatility scaling)
- **Limit Order Book simulation** (Hawkes process + price-time priority matching)
- **Corporate actions** (splits, dividends) with proper cash drag adjustment
- **Performance attribution** (alpha vs beta vs execution cost vs cash drag)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Event-Driven Engine                         │
│                                                                 │
│   TICK → SIGNAL → ORDER → FILL → UPDATE → (repeat per step)    │
│                                                                 │
│   ┌──────────┐  ┌──────────┐  ┌──────────────┐  ┌───────────┐  │
│   │ Market   │→ │ Signal   │→ │ Order        │→ │ Portfolio │  │
│   │ Data     │  │ Generator│  │ Generator    │  │ Update    │  │
│   └──────────┘  └──────────┘  └──────┬───────┘  └───────────┘  │
│                                      │                          │
│                   ┌──────────────────┼──────────────────┐       │
│                   ▼                  ▼                  ▼       │
│            ┌──────────┐    ┌──────────────┐    ┌────────────┐  │
│            │ Slippage │    │ Impact Model │    │ LOB Sim    │  │
│            │ Model    │    │ (Almgren-    │    │ (Hawkes)   │  │
│            │          │    │  Chriss)     │    │            │  │
│            └──────────┘    └──────────────┘    └────────────┘  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Features

| Feature | Description |
|---|---|
| **Almgren-Chriss Impact** | Permanent (η) + temporary (λ) impact with non-linear scaling (γ) |
| **Dynamic Slippage** | Volume/volatility regime-dependent; non-linear above 5% ADV |
| **LOB Simulator** | Hawkes process for event generation; price-time priority matching |
| **Portfolio Management** | Cash, positions, margin, corporate actions (splits, dividends) |
| **Performance Attribution** | Decompose PnL: alpha + beta + execution cost + cash drag |
| **Institutional Metrics** | Deflated Sharpe, CVaR, Max Drawdown, Turnover, Implementation Shortfall |
| **Look-Ahead Protection** | Strategies receive only market data available at each step |
| **Reproducibility** | Seed fixation, deterministic execution paths |

---

## Quick Start

### Local Installation

```bash
git clone https://github.com/vanaprosto940-sudo/execution-aware-backtester.git
cd execution-aware-backtester
pip install -e ".[dev]"
```

### Run Backtest

```python
from exec_backtest.config import BacktestConfig
from exec_backtest.engine import ExecutionEngine
import polars as pl

# Load or generate data
df = pl.read_parquet("data/synthetic_ohlcv.parquet")

# Configure
config = BacktestConfig(
    data__symbols=["AAPL"],
    risk__initial_capital=1_000_000,
    strategy__lookback=20,
)

# Run
engine = ExecutionEngine(config)
results = engine.run(df)

print(results["metrics"])
```

### Docker

```bash
# Generate synthetic data
docker compose -f docker/docker-compose.yml run data-generator

# Run backtest
docker compose -f docker/docker-compose.yml run backtester
```

---

## Data

### Synthetic Data Generation

```bash
python data/generate_synthetic.py --output data/synthetic_ohlcv.parquet --ohlcv --n-bars 5000
python data/generate_synthetic.py --output data/lob_events.parquet --n-events 50000
```

### Supported Data Sources

| Source | Status |
|---|---|
| Synthetic (Hawkes LOB) | ✅ Implemented |
| Parquet / CSV | ✅ Implemented |
| Binance REST API | 🔲 Interface (TODO) |
| Kraken WebSocket | 🔲 Interface (TODO) |

---

## Bybit paper-trading data capture

Run a 60-second public market capture for the two default USDT perpetuals in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m exec_backtest.market_capture --directory output/bybit --symbols BTCUSDT ETHUSDT --seconds 60 --max-mib 1024
```

The command records instrument metadata, trades, tickers, L2 updates, and announcement
versions in arrival order in Parquet. It reports stream counts and interruptions in
`capture-status.json`. Run it with the same output directory to resume the archive.
A reconnect or capture restart requires a fresh orderbook snapshot. The capture stops
when the local queue loses an event or the configured Parquet budget is reached.

To collect newly activated USDT perpetuals alongside the fixed symbols, enable
`--follow-listings` in the capture command:

```powershell
.\.venv\Scripts\python.exe -m exec_backtest.market_capture --directory output/listings --symbols BTCUSDT ETHUSDT --follow-listings --seconds 3600
```

In this mode, capture compares a startup catalogue with subsequent polls.
Once a regular USDT perpetual first appears as Trading, capture writes its
instrument metadata and opens an independent public WebSocket subscription.
Pre-market contracts qualify after they convert to regular contracts. A
restarted capture also restores previously archived contracts that still
qualify, up to the configured capacity. The first recorded book is the first
snapshot received after subscription. Data between exchange launch and
discovery or connection may be missing.

The default poll interval is 10 seconds and the default capacity is 24
additional symbols per session. Use `--listing-poll-seconds` and
`--max-listing-symbols` to change them. The status report shows additional
symbols, symbols with snapshots, catalogue failures, and any listings skipped
at capacity. The listing mode is exposed in the standalone recorder. The
continuous pilot trades its configured paper universe.

Bybit V5 references cover the [public connection](https://bybit-exchange.github.io/docs/v5/ws/connect),
[orderbook](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook) and
[announcements](https://bybit-exchange.github.io/docs/v5/announcement), and the
[instrument catalogue](https://bybit-exchange.github.io/docs/v5/market/instrument).

## Paper replay and reports

Compare the price/volume control and the version that confirms momentum with trade
flow. Each run starts with a separate virtual 40 USDT balance. Both commands read the
same archive and keep its SHA-256 digest in the reports.

```powershell
.\.venv\Scripts\python.exe -m exec_backtest.paper_replay --directory output/bybit --run-id volume-001 --strategy price_volume --journal output/paper.sqlite --excel output/volume-001.xlsx
.\.venv\Scripts\python.exe -m exec_backtest.paper_replay --directory output/bybit --run-id flow-001 --strategy price_flow --journal output/paper.sqlite --excel output/flow-001.xlsx
```

Replay makes a decision at the recorded event ordinal and matches on a later fresh
book after the configured latency. It applies IOC price limits and taker fees. The
isolated-margin and maintenance inputs are recorded in each run's settings. Funding
requires a recorded settlement with its applicable rate and mark price.

A run ID identifies one immutable archive and configuration. Repeat the same command
to recover an Excel export from an unchanged input. Use a new run ID for an extended
archive or different settings.

The reference round trip and SQLite → Excel reconciliation run on synthetic data.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -o addopts= -q tests/test_paper_replay.py::test_spec_scenario_matches_exact_equity_and_replays_identically
```

## Comparing paper entries and exposure

Run the following from the repository root on a **completed** pilot archive.
Running from `src` selects this checkout even if the virtual environment has an
older non-editable install. This command works offline and writes a timestamped
`output/comparison-*.json` beside the capture directory.

```powershell
Push-Location .\src
try {
    ..\.venv\Scripts\python.exe -m exec_backtest.paper_compare --directory ..\output\pilot-8h
} finally {
    Pop-Location
}
```

All eight portfolios start with 40 virtual USDT. The comparison reads the archive
once in arrival order, sharing immutable book snapshots and trailing features.
Each portfolio has its own pending orders, positions, margin, fees and stops.

| Run | Entry rule | Leverage | Risk budget per entry |
| --- | --- | ---: | ---: |
| baseline | price_flow | 3x | 1% |
| volume | price_volume | 3x | 1% |
| pause | flow_pause | 3x | 1% |
| cost | flow_cost | 3x | 1% |
| selective | flow_selective | 3x | 1% |
| leverage_only | price_flow | 10x | 1% |
| larger_size | price_flow | 10x | 3% |
| selective_larger | flow_selective | 10x | 3% |

The pause blocks new entries in **any** symbol for 60 seconds after becoming flat,
including after liquidation. Partial exits keep the position active. The cost filter
requires the absolute trailing move in basis points to exceed the sum of two taker
fees, the current spread and two IOC slippage allowances. This is a screening
hypothesis about past momentum. Future returns are unknown. Both variants keep
the original flow test and exit rules. `flow_selective` combines the two filters.
Use any of these names with `--strategy` in paper replay or a fresh pilot.
Defaults stay unchanged. Higher exposure scenarios are offline stress tests only.

For a matching default pilot, look for `pilot_check: matched`. The check compares
the archive digest, terminal state and individual fills to the read-only SQLite
journal, allowing the run ID to differ. Investigate mismatches before interpreting
any comparison. With another pilot configuration or no journal, the baseline
is an independent reference.

- `closed_after_fees` sums complete round trips after trading fees. It excludes
  open positions, liquidations and funding. Check those separately.
- `cash_change` includes every posted fee, liquidation and recorded funding payment.
  Funding is only modeled for recorded settlements. `end_return_pct` includes
  mark-to-market P&L and is null when the ending mark is stale or missing.
- Compare entry counts, mean entry notional, drawdown and liquidations alongside
  returns. Leverage changes required margin. Position size can remain capped by
  risk budget, available depth or lot size.
- Treat the first recording as exploratory. Freeze the rules and repeat on fresh,
  non-overlapping captures before drawing conclusions. A flat run with zero fills
  gives no evidence of an edge.

## Signal and exit research on a completed pilot

From the repository root in PowerShell, use the same local recording as the
comparison. This is offline and leaves the archive and pilot journal untouched.

```powershell
Push-Location .\src
try {
    ..\.venv\Scripts\python.exe -m exec_backtest.paper_research --directory ..\output\pilot-8h
} finally {
    Pop-Location
}
```

The command creates a new `output/research-*.json` beside the pilot directory.
Check `pilot_check` first. The command returns a nonzero status unless the
reference replay matches the pilot journal. The control checks the input digest,
settings, final state and fills. No research policy is enabled in the pilot.

### Portfolio comparisons

The three reference portfolios are `baseline`, `selective` and `pause`. The six
experiments below change only the indicated rules relative to `pause`, which
waits 60 seconds after becoming flat. They keep the same exposure limits,
100 ms execution latency, 40 USDT start, 3x leverage and 1% risk budget.

| Experiment | Rule |
| --- | --- |
| pause_depth | Require five levels per side and at least 10% signed quantity imbalance in the trade direction, using (bid quantity − ask quantity) / total quantity. |
| pause_trend | Require at least 5 bp of aligned midprice movement from 150 to 30 seconds before the decision. |
| pause_both | Require both entry tests. |
| pause_target | Submit a close when the visible full-size exit would net at least 5 bp. |
| pause_trail | Arm at 10 bp net and submit a close after a 5 bp decline from the observed high. |
| pause_both_trail | Combine both entry tests with the trailing exit. |

A basis point (bp) is 0.01% of entry notional. Trend samples are at least one
second apart and at most two seconds old at each historical boundary. Gaps reset
the trend and untriggered trailing high. Ordinary exits have priority. Profit
triggers use visible depth after both fees. The order can fill only on a later
book, so its profit can disappear. Unfilled or partial profit exits retry on
subsequent eligible decisions. All thresholds are exploratory.

### Identical entries at different horizons

`entry_studies` tracks actual entry fills of `baseline` and `pause`, independently
of later portfolio decisions. For each original quantity the first valid book
at or after 30, 60, 180, 300 and 900 seconds sets a tick-rounded IOC limit.
The first later book after latency determines the hypothetical fill. Both fees
are charged. A market gap, a book interruption longer than two seconds, an
incomplete fill or the end of the archive can leave a horizon unmeasured.
Check the counts. Missing observations are never counted as zero returns.

Compare `paired_mean_net_bps` across horizons on entries with all five outcomes.
Also inspect coverage, individual observations, medians and the unpaired means.
These overlapping hypothetical exits ignore portfolio constraints, funding,
liquidation and earlier exits. Do not sum them into a portfolio return.

Use `runs` for actual simulated portfolio comparisons. Inspect closed net per
trade, trade count, drawdown, liquidations, recorded funding and any open risk.
A missing final mark gives a null end return. Compare against staying flat.
Choose rules before collecting a new, non-overlapping validation sample and
keep the same rules on that sample. Reusing the exploratory tape can overfit it.

## Continuous paper pilot

Use a fresh pilot directory and run the short session from PowerShell.

```powershell
.\.venv\Scripts\python.exe -m exec_backtest.paper_pilot --directory output/pilot --run-id pilot-001 --symbols BTCUSDT ETHUSDT --seconds 60 --excel
```

Use `--seconds 28800` for an eight-hour session. Run the same command with the same
directory, run ID, strategy and symbol list to resume the same virtual portfolio.
The pilot reconstructs the saved checkpoint from Parquet, then processes any later
committed data. A new capture session records a gap before receiving fresh quotes.

`capture-status.json` records elapsed time, Parquet growth, download counts, observed
disconnects, and mean and maximum feed delay. Delay is the difference between the
local receive time and the exchange timestamp, so it includes clock offset.
`paper.sqlite` is updated after each committed batch. `--excel` exports it on exit.

## Validation

### Look-Ahead Bias Prevention

The `timestamp` column marks when each row becomes available. Use the bar's closing time
for completed OHLCV bars. Rows with a missing timestamp are skipped. The engine processes
one step per distinct timestamp in ascending order, preserving input order within each step.

At time `t`, both the built-in momentum strategy and a custom `generate(data, current_idx)`
receive every row with `timestamp <= t`, including all symbols observed at `t`. The engine
checks this history before generating signals. `current_idx` counts distinct timestamps
from zero. Orders and fills use the current tick's prices and require a row for the symbol
at `t`.

### Test Coverage

```bash
pytest tests/ -v --cov=src/exec_backtest --cov-report=html
# Target: ≥ 80% coverage
```

| Test Module | Coverage |
|---|---|
| `test_impact.py` | AC model monotonicity & boundaries |
| `test_engine.py` | Event-loop integrity, fill consistency |
| `test_no_lookahead.py` | Future-price invariance for built-in and custom signals and fills |
| `test_attribution.py` | `sum(components) ≈ total_return` |

---

## Metrics

| Metric | Description |
|---|---|
| **Deflated Sharpe** | Sharpe ratio adjusted for multiple testing bias (Bailey-Lopez de Prado) |
| **CVaR (95%)** | Conditional Value at Risk / Expected Shortfall |
| **Max Drawdown** | Peak-to-trough decline (as % of NAV) |
| **Turnover** | `sum(|trade_value|) / (2 × avg_NAV)` |
| **Implementation Shortfall** | Average slippage + impact cost (bps) |
| **Cost as % of Alpha** | `total_execution_cost / gross_alpha × 100` |

---

## Limitations

1. **Synthetic Data:** LOB data is generated via Hawkes process. Real market microstructure may differ.
2. **No Real Latency/Jitter:** Network latency, order queue position, and exchange jitter are not modeled.
3. **Simplified Funding:** Margin and leverage are modeled at a high level; no repo rates, borrow costs, or hard-to-borrow logic.
4. **Single-Venue:** No smart order routing, no dark pools, no multi-venue fragmentation.
5. **No Adaptive Strategies:** Signal generators are static; no online learning or reinforcement learning integration.

---

## Roadmap

- [ ] Real market data adapters (Binance, Kraken REST/WebSocket)
- [ ] Latency modeling (exchange delay, network jitter)
- [ ] Multi-venue support with smart order routing
- [ ] Borrow cost & hard-to-borrow modeling
- [ ] Online strategy adaptation (RL / Bayesian optimization)
- [ ] GPU acceleration for LOB simulation (CuPy / Numba CUDA)
- [ ] Interactive dashboard (Streamlit / Dash)

---

## Project Structure

```
execution-aware-backtester/
├── src/exec_backtest/
│   ├── config.py          # Pydantic configs
│   ├── engine.py          # Event-driven loop
│   ├── impact_models.py   # Almgren-Chriss (numba)
│   ├── slippage.py        # Dynamic slippage
│   ├── lob_simulator.py   # Hawkes LOB
│   ├── portfolio.py       # Positions, cash, corporate actions
│   ├── attribution.py     # PnL decomposition
│   └── metrics.py         # Deflated Sharpe, CVaR, etc.
├── tests/
│   ├── test_impact.py
│   ├── test_engine.py
│   ├── test_no_lookahead.py
│   └── test_attribution.py
├── data/
│   └── generate_synthetic.py
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── .github/workflows/ci.yml
├── pyproject.toml
├── README.md
└── LICENSE
```

---

## Bybit announcement reaction study

Run the offline study on the Parquet archive written by market capture or the
continuous paper pilot. It emits JSON with one row per announcement version
and exact USDT contract in the title. Unmatched and spot announcements are
reported with a reason.

```powershell
.\.venv\Scripts\python.exe -m exec_backtest.announcement_study --directory output/pilot |
  Set-Content -Encoding utf8 output/announcement-study.json
```

The report compares quotes at receipt and at the first qualifying book, then
at 1, 5 and 10 minutes from each anchor. Receipt uses the first subsequent
two-sided quote. The second anchor requires archived Trading metadata for the
USDT perpetual and sufficient best-quote size for a minimum order on each
side. Scheduled listing time is a lower bound. The search lasts 15 minutes
from that bound or receipt, whichever is later. A revision of the same
announcement supersedes any pending executable anchor. Scheduled delistings
end observation at the stated time.

Each measurement takes the first qualifying quote at or after its target
within five seconds by default. Change the tolerance with
`--max-quote-delay-ms`. The report includes quoted notional at each best price,
spread and midpoint movement in basis points. Missing observations describe
capture gaps, unavailable quotes or an archive that ended early. These
measurements describe market quotes. Strategy warmup, fills and fees are
outside this study. Capture with `--follow-listings` can provide the Trading
metadata and orderbook updates for contracts activated during a session.

## License

MIT License. See [LICENSE](LICENSE) for details.
