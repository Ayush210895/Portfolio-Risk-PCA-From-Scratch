"""Portfolio risk calculations."""

from __future__ import annotations

import math

from .linalg import dot, mat_vec


def portfolio_variance(weights: list[float], covariance: list[list[float]]) -> float:
    return dot(weights, mat_vec(covariance, weights))


def portfolio_volatility(weights: list[float], covariance: list[list[float]]) -> float:
    return math.sqrt(portfolio_variance(weights, covariance))


def risk_contributions(weights: list[float], covariance: list[list[float]]) -> list[float]:
    variance = portfolio_variance(weights, covariance)
    if variance <= 0:
        raise ValueError("Portfolio variance must be positive")
    marginal = mat_vec(covariance, weights)
    return [weight * value / variance for weight, value in zip(weights, marginal)]
