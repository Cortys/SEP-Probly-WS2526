import math
import numpy as np


class MixtureDistribution:
    """Finite mixture distribution base class."""
    def __init__(self, weights):
        weights = np.asarray(weights, dtype=float)
        if weights.ndim != 1:
            raise ValueError("weights must be a 1-dimensional array")
        if weights.size == 0:
            raise ValueError("weights must contain at least one component")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("weights must be finite and non-negative")
        total = float(np.sum(weights))
        if total <= 0:
            raise ValueError("weights must have positive total mass")
        self.weights = weights / total

    @property
    def n_components(self):
        return int(self.weights.size)

    def component_logpdf(self, x, component):
        raise NotImplementedError

    def logpdf(self, x):
        values = [self.component_logpdf(x, i) + np.log(self.weights[i]) for i in range(self.n_components)]
        stacked = np.stack(values, axis=0)
        max_value = np.max(stacked, axis=0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            shifted = np.exp(stacked - max_value)
            log_sum = np.log(np.sum(shifted, axis=0)) + max_value
        return np.where(np.isposinf(max_value), np.inf, np.where(np.isneginf(max_value), -np.inf, log_sum))
    log_pdf = logpdf
    log_likelihood = logpdf

    def pdf(self, x):
        return np.exp(self.logpdf(x))

    def _rvs(self, size):
        raise NotImplementedError

    def rvs(self, size=1):
        return self._rvs(size)

    def sample(self, size=1):
        return self.rvs(size)


class ArrayDirichletMixture(MixtureDistribution):
    """Mixture of Dirichlet distributions over simplex arrays."""
    def __init__(self, weights, alphas):
        super().__init__(weights)
        alphas = np.asarray(alphas, dtype=float)
        if alphas.ndim != 2:
            raise ValueError("alphas must be 2-dimensional: (n_components, simplex_size)")
        if alphas.shape[0] != self.n_components:
            raise ValueError("alphas first dimension must match number of components")
        if alphas.shape[1] == 0 or not np.all(np.isfinite(alphas)) or np.any(alphas <= 0):
            raise ValueError("alphas must be positive and finite")
        self.alphas = alphas
        alpha_sums = alphas.sum(axis=1, keepdims=True)
        self._component_means = alphas / alpha_sums
        self._mean = np.sum(self.weights[:, None] * self._component_means, axis=0)
        eye = np.eye(alphas.shape[1])
        denominator = alpha_sums ** 2 * (alpha_sums + 1.0)
        diag = alphas * (alpha_sums - alphas)
        component_covariances = (diag[:, :, None] * eye[None, :, :] -
                                alphas[:, :, None] * alphas[:, None, :]) / denominator
        delta = self._component_means - self._mean
        self._covariance = np.sum(self.weights[:, None, None] *
                                 (component_covariances + delta[:, :, None] * delta[:, None, :]),
                                 axis=0)

    @property
    def mean(self):
        return self._mean.copy()

    @property
    def covariance(self):
        return self._covariance.copy()

    @property
    def dimension(self):
        return int(self.alphas.shape[1])

    def component_logpdf(self, x, component):
        x = np.asarray(x, dtype=float)
        alpha = self.alphas[component]
        if x.ndim == 0:
            if alpha.size != 1:
                return -np.inf
            x = x.reshape(1)
        if x.shape[-1] != alpha.size:
            raise ValueError("x must have last dimension equal to simplex size")
        tol = 1e-8
        outside = np.any((x < -tol) | (x > 1.0 + tol) | np.isnan(x), axis=-1)
        x = np.clip(x, 0.0, 1.0)
        invalid = outside | (np.abs(x.sum(axis=-1) - 1.0) > tol)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_x = np.where(x > 0.0, np.log(x), 0.0)
            log_terms = (alpha - 1.0) * log_x
        log_terms = np.where((x == 0.0) & (alpha < 1.0), -np.inf, log_terms)
        log_norm = math.lgamma(float(alpha.sum())) - sum(math.lgamma(float(a)) for a in alpha)
        log_pdf = log_norm + np.sum(log_terms, axis=-1)
        return np.where(invalid, -np.inf, log_pdf)

    def _rvs(self, size):
        if size is None:
            size = ()
        elif isinstance(size, (int, np.integer)):
            size = (size,)
        size = tuple(size)
        total = int(np.prod(size)) if size else 1
        dimension = self.alphas.shape[1]
        if total == 0:
            return np.empty(size + (dimension,))
        components = np.random.choice(self.n_components, size=total, p=self.weights)
        samples = np.empty(size + (dimension,))
        flat = samples.reshape((total, dimension))
        for component in range(self.n_components):
            indices = np.nonzero(components == component)[0]
            if indices.size:
                gamma = np.random.gamma(self.alphas[component], 1.0, size=indices.size)
                gamma_sums = gamma.sum(axis=1)
                if np.any(gamma_sums == 0):
                    gamma = np.where(gamma_sums[:, None] == 0, self.alphas[component], gamma)
                    gamma_sums = gamma.sum(axis=1)
                flat[indices] = gamma / gamma_sums[:, None]
        return samples

    def logp(self, x):
        return self.logpdf(x)

    def density(self, x):
        return self.pdf(x)
