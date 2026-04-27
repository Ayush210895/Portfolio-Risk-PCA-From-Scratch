"""Small linear algebra helpers for educational ML implementations."""

from __future__ import annotations

import math


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def mat_vec(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [dot(row, vector) for row in matrix]


def vector_norm(vector: list[float]) -> float:
    return math.sqrt(dot(vector, vector))


def normalize(vector: list[float]) -> list[float]:
    norm = vector_norm(vector)
    if norm == 0:
        raise ValueError("Cannot normalize a zero vector")
    return [value / norm for value in vector]


def subtract_outer_product(matrix: list[list[float]], value: float, vector: list[float]) -> list[list[float]]:
    return [
        [entry - value * vector[row_idx] * vector[col_idx] for col_idx, entry in enumerate(row)]
        for row_idx, row in enumerate(matrix)
    ]


def column_means(rows: list[list[float]]) -> list[float]:
    if not rows:
        raise ValueError("rows cannot be empty")
    n_features = len(rows[0])
    return [sum(row[col] for row in rows) / len(rows) for col in range(n_features)]


def covariance_matrix(rows: list[list[float]]) -> list[list[float]]:
    if len(rows) < 2:
        raise ValueError("Need at least two rows to compute covariance")
    means = column_means(rows)
    n_features = len(means)
    cov = [[0.0 for _ in range(n_features)] for _ in range(n_features)]
    for row in rows:
        centered = [value - mean for value, mean in zip(row, means)]
        for i in range(n_features):
            for j in range(n_features):
                cov[i][j] += centered[i] * centered[j]
    denom = len(rows) - 1
    return [[value / denom for value in row] for row in cov]


def annualize_covariance(covariance: list[list[float]], periods_per_year: int = 252) -> list[list[float]]:
    return [[value * periods_per_year for value in row] for row in covariance]
