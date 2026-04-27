"""Principal component analysis implemented with power iteration."""

from __future__ import annotations

from dataclasses import dataclass, field

from .linalg import covariance_matrix, dot, mat_vec, normalize, subtract_outer_product


@dataclass(frozen=True)
class PrincipalComponent:
    eigenvalue: float
    eigenvector: list[float]
    explained_variance_ratio: float


@dataclass
class PCA:
    n_components: int
    max_iter: int = 500
    tolerance: float = 1e-10
    components_: list[PrincipalComponent] = field(default_factory=list)

    def fit(self, rows: list[list[float]]) -> "PCA":
        covariance = covariance_matrix(rows)
        total_variance = sum(covariance[i][i] for i in range(len(covariance)))
        if total_variance <= 0:
            raise ValueError("Total variance must be positive")
        working = [row.copy() for row in covariance]
        components: list[PrincipalComponent] = []
        for component_index in range(self.n_components):
            vector = [1.0 if idx == component_index % len(working) else 0.5 for idx in range(len(working))]
            vector = normalize(vector)
            eigenvector = power_iteration(working, vector, self.max_iter, self.tolerance)
            eigenvalue = dot(eigenvector, mat_vec(working, eigenvector))
            components.append(
                PrincipalComponent(
                    eigenvalue=eigenvalue,
                    eigenvector=eigenvector,
                    explained_variance_ratio=eigenvalue / total_variance,
                )
            )
            working = subtract_outer_product(working, eigenvalue, eigenvector)
        self.components_ = components
        return self


def power_iteration(
    matrix: list[list[float]],
    initial: list[float],
    max_iter: int,
    tolerance: float,
) -> list[float]:
    vector = initial
    for _ in range(max_iter):
        candidate = mat_vec(matrix, vector)
        if all(abs(value) < tolerance for value in candidate):
            break
        candidate = normalize(candidate)
        delta = sum(abs(a - b) for a, b in zip(candidate, vector))
        vector = candidate
        if delta < tolerance:
            break
    return vector
