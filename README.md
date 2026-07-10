# Regime Backtester

An event-driven Python backtester for long-only, regime-aware portfolio strategies.

The project combines trend following, market regime
detection, portfolio ranking, risk controls and realistic execution costs in one
reproducible research workflow.

## Highlights

- Regime routing for trending, sideways and chaotic markets
- Cross-sectional signal ranking
- Volatility-aware position sizing
- Portfolio and risk-group exposure limits
- Drawdown-based de-risking
- Position replacement when stronger signals appear
- Next-open execution with commission, spread and slippage
- Annual walk-forward reports and SPY comparison

## Walk-Forward Results: 2000–2025

I ran the current configuration separately for every calendar year from 2000
through 2025 and compared it with buying and holding SPY over the same period.

| Metric | Strategy | SPY |
|---|---:|---:|
| Compounded return | 1,458.89% | 570.55% |
| Annualized return | 11.14% | 7.59% |
| Average annual max drawdown | 9.15% | 15.61% |
| Positive years | 20 of 26 | 20 of 26 |
| Years outperforming SPY | 16 of 26 | — |

<br>

| Year | Strategy | SPY | Difference | Strategy DD | SPY DD |
|---:|---:|---:|---:|---:|---:|
| 2000 | -9.42% | -8.85% | -0.57 pp | 11.56% | 17.13% |
| 2001 | -4.01% | -10.13% | +6.12 pp | 4.64% | 28.81% |
| 2002 | -3.46% | -22.42% | +18.96 pp | 5.22% | 32.97% |
| 2003 | 16.01% | 24.18% | -8.17 pp | 8.26% | 13.73% |
| 2004 | 13.92% | 10.75% | +3.18 pp | 6.34% | 7.53% |
| 2005 | 12.57% | 5.33% | +7.25 pp | 5.66% | 6.96% |
| 2006 | 6.37% | 13.84% | -7.48 pp | 9.88% | 7.59% |
| 2007 | 6.84% | 5.33% | +1.50 pp | 9.87% | 9.92% |
| 2008 | -3.87% | -36.24% | +32.36 pp | 8.87% | 47.12% |
| 2009 | 35.37% | 22.65% | +12.71 pp | 8.00% | 27.13% |
| 2010 | 1.61% | 13.14% | -11.53 pp | 9.79% | 15.70% |
| 2011 | 5.77% | 0.85% | +4.92 pp | 13.12% | 18.61% |
| 2012 | 6.38% | 14.17% | -7.79 pp | 12.67% | 9.69% |
| 2013 | 26.86% | 29.00% | -2.14 pp | 5.60% | 5.55% |
| 2014 | 2.48% | 14.56% | -12.08 pp | 13.16% | 7.27% |
| 2015 | 10.76% | 1.29% | +9.47 pp | 10.03% | 11.91% |
| 2016 | 5.38% | 13.59% | -8.20 pp | 7.46% | 9.19% |
| 2017 | 23.15% | 20.78% | +2.36 pp | 6.91% | 2.61% |
| 2018 | -2.87% | -5.25% | +2.38 pp | 13.74% | 19.35% |
| 2019 | 14.99% | 31.09% | -16.10 pp | 12.26% | 6.62% |
| 2020 | 28.26% | 17.24% | +11.03 pp | 12.40% | 33.72% |
| 2021 | 26.46% | 30.51% | -4.05 pp | 7.57% | 5.11% |
| 2022 | -10.09% | -18.65% | +8.56 pp | 10.09% | 24.50% |
| 2023 | 31.46% | 26.71% | +4.75 pp | 12.39% | 9.97% |
| 2024 | 35.77% | 25.59% | +10.18 pp | 6.62% | 8.41% |
| 2025 | 35.92% | 18.01% | +17.91 pp | 5.72% | 18.76% |

Each year starts again with $10,000. The compounded figures above chain those
independent annual returns; they are not produced by one continuous portfolio.

The early results also use a smaller investable universe because several current
symbols did not yet have sufficient history. Five assets were traded in 2000,
six in 2001 and eight in 2002. The present-day universe therefore introduces
survivorship and selection bias, and these figures should be treated as research
results rather than a claim of achievable live performance.

## Installation

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the configured backtest:

```bash
python -m src.main
```

Run one calendar year:

```bash
python -m src.main --year 2025
```

Run a walk-forward comparison:

```bash
python -m src.main --walk-forward 2015 2025
```

The summary is written to:

```text
reports/walk_forward/walk_forward_summary.csv
```

## Project Structure

```text
config/config.yaml           strategy and risk settings
src/backtesting/             engine, execution, metrics and reports
src/strategies/              trend strategies and regime routing
src/risk/                    portfolio risk and market filter
src/portfolio/               positions, cash and trade accounting
src/portfolio_selection/     ranking and entry validation
src/data/                    historical market data loading
src/main.py                  command-line entry point
```

## Disclaimer

This repository is provided for educational and research purposes. It does not
constitute investment advice and no performance result is guaranteed.
