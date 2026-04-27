# Portfolio Risk PCA From Scratch

Finance-focused ML project that decomposes portfolio risk with principal component analysis implemented from first principles. The goal is to show quant-style feature engineering and risk analytics without hiding the core model behind a high-level ML library.

## What It Demonstrates

| Area | From-scratch implementation |
| --- | --- |
| Return engineering | Log returns from asset price history |
| Risk modeling | Covariance matrix, annualized volatility, marginal risk contributions |
| PCA | Power iteration, eigenvalue/eigenvector extraction, deflation |
| Reporting | Reproducible Markdown report for portfolio review |
| Testing | Unit tests for returns, covariance, PCA, and risk contribution math |

## Why This Is Useful

PCA is a common technique in quantitative finance because it can identify broad latent risk factors across assets. In a portfolio context, this helps answer questions such as:

- Is risk concentrated in one market factor?
- Which asset dominates the first principal component?
- How much risk does each holding contribute to an equal-weight portfolio?

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
PYTHONPATH=src python3 scripts/run_analysis.py
PYTHONPATH=src python3 -m unittest discover -s tests
```

The analysis writes `reports/portfolio_risk_report.md`.

## Project Structure

```text
.
|-- data/sample_prices.csv
|-- reports/portfolio_risk_report.md
|-- scripts/run_analysis.py
|-- src/portfolio_risk_pca_from_scratch/
|   |-- data.py
|   |-- linalg.py
|   |-- pca.py
|   `-- risk.py
`-- tests/test_portfolio_risk_pca.py
```

## Notes

- The bundled CSV is a small deterministic sample so the repo runs offline.
- The code is intentionally standard-library only for the core model path.
- For a larger version, replace `data/sample_prices.csv` with adjusted close prices for a broader ETF or equity universe.
