import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

class DistributionFitter:
    def __init__(self, data):
        self.data = data
        self.distributions = {
            'gamma': stats.gamma,
            'lognormal': stats.lognorm,
            'inverse_gaussian': stats.invgauss,
            'weibull_min': stats.weibull_min,
            'skew_normal': stats.skewnorm
        }

    def fit_distribution(self, distribution_name):
        dist = self.distributions[distribution_name]
        params = dist.fit(self.data)
        return params

    def goodness_of_fit(self, distribution_name, params):
        dist = self.distributions[distribution_name]
        # Kolmogorov-Smirnov test
        ks_statistic, ks_p_value = stats.kstest(self.data, distribution_name, args=params)
        # Wasserstein distance
        wasserstein_distance = stats.wasserstein_distance(self.data, dist.rvs(*params, size=len(self.data)))
        return ks_statistic, ks_p_value, wasserstein_distance

    def aic(self, distribution_name, params):
        n = len(self.data)
        log_likelihood = np.sum(np.log(self.distributions[distribution_name].pdf(self.data, *params)))
        aic_value = 2 * len(params) - 2 * log_likelihood
        return aic_value

    def bic(self, distribution_name, params):
        n = len(self.data)
        log_likelihood = np.sum(np.log(self.distributions[distribution_name].pdf(self.data, *params)))
        bic_value = np.log(n) * len(params) - 2 * log_likelihood
        return bic_value

    def plot_distribution(self, distribution_name, params):
        x = np.linspace(min(self.data), max(self.data), 100)
        pdf = self.distributions[distribution_name].pdf(x, *params)
        plt.figure(figsize=(10, 6))
        plt.hist(self.data, density=True, bins=30, alpha=0.5, label='Data')
        plt.plot(x, pdf, label=distribution_name)
        plt.title(f'Distribution Fit: {distribution_name}')
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.legend()
        plt.show()
