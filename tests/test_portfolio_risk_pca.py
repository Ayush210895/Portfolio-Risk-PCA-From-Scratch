import unittest

from portfolio_risk_pca_from_scratch import PCA, covariance_matrix, log_returns, portfolio_volatility, risk_contributions


class PortfolioRiskPcaTests(unittest.TestCase):
    def test_log_returns_create_one_less_row(self):
        prices = [[100.0, 50.0], [101.0, 49.5], [102.0, 50.0]]

        returns = log_returns(prices)

        self.assertEqual(len(returns), 2)
        self.assertEqual(len(returns[0]), 2)

    def test_covariance_matrix_is_square(self):
        rows = [[0.01, 0.02], [0.03, 0.01], [-0.02, 0.00]]

        covariance = covariance_matrix(rows)

        self.assertEqual(len(covariance), 2)
        self.assertEqual(len(covariance[0]), 2)
        self.assertAlmostEqual(covariance[0][1], covariance[1][0])

    def test_pca_explains_variance(self):
        rows = [[1.0, 1.1], [2.0, 2.1], [3.0, 3.1], [4.0, 4.2]]

        pca = PCA(n_components=1).fit(rows)

        self.assertEqual(len(pca.components_), 1)
        self.assertGreater(pca.components_[0].explained_variance_ratio, 0.95)

    def test_risk_contributions_sum_to_one(self):
        covariance = [[0.04, 0.01], [0.01, 0.09]]
        weights = [0.5, 0.5]

        contributions = risk_contributions(weights, covariance)

        self.assertGreater(portfolio_volatility(weights, covariance), 0)
        self.assertAlmostEqual(sum(contributions), 1.0)


if __name__ == "__main__":
    unittest.main()
