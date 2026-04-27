#!/usr/bin/env python3
"""Run portfolio PCA and risk decomposition analysis."""

from __future__ import annotations

from pathlib import Path

from portfolio_risk_pca_from_scratch import PCA, load_price_csv, log_returns, portfolio_volatility, risk_contributions
from portfolio_risk_pca_from_scratch.linalg import annualize_covariance, covariance_matrix


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    table = load_price_csv(ROOT / "data/sample_prices.csv")
    returns = log_returns(table.prices)
    daily_covariance = covariance_matrix(returns)
    annual_covariance = annualize_covariance(daily_covariance)
    weights = [1 / len(table.symbols) for _ in table.symbols]
    volatility = portfolio_volatility(weights, annual_covariance)
    contributions = risk_contributions(weights, annual_covariance)
    pca = PCA(n_components=3).fit(returns)

    report = render_report(table.symbols, len(returns), volatility, contributions, pca)
    output = ROOT / "reports/portfolio_risk_report.md"
    output.write_text(report, encoding="utf-8")
    print(output)


def render_report(
    symbols: list[str],
    n_return_rows: int,
    volatility: float,
    contributions: list[float],
    pca: PCA,
) -> str:
    lines = [
        "# Portfolio Risk PCA Report",
        "",
        f"- Assets: {', '.join(symbols)}",
        f"- Return rows: {n_return_rows}",
        f"- Equal-weight annualized volatility: {volatility:.2%}",
        "",
        "## Risk Contributions",
        "",
        "| Asset | Contribution |",
        "| --- | ---: |",
    ]
    for symbol, contribution in zip(symbols, contributions):
        lines.append(f"| {symbol} | {contribution:.2%} |")

    lines.extend(
        [
            "",
            "Negative contributions indicate assets that reduced equal-weight portfolio variance over this sample.",
            "",
            "## Principal Components",
            "",
            "| Component | Eigenvalue | Explained Variance | Dominant Loading |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for idx, component in enumerate(pca.components_, start=1):
        dominant_index = max(range(len(component.eigenvector)), key=lambda col: abs(component.eigenvector[col]))
        dominant = f"{symbols[dominant_index]} ({component.eigenvector[dominant_index]:.4f})"
        lines.append(
            f"| PC{idx} | {component.eigenvalue:.8f} | "
            f"{component.explained_variance_ratio:.2%} | {dominant} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
