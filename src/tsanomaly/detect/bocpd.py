"""Bayesian Online Changepoint Detection.

Adams & MacKay (2007) run-length posterior over the standardized-residual
stream, Normal-Inverse-Gamma conjugate model (Student-t predictive), constant
hazard, truncated run-length vector. Used to distinguish a *regime change*
(the process restarted -- level shift after a deploy) from an anomaly (a
deviation that will return): during a persistent episode, if the MAP run
length tracks the episode's own age, the data restarted when the episode
began -> ``REGIME_CHANGE`` + fast relearn, not an endless anomaly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


class Bocpd:
    def __init__(self, hazard: float = 1 / 500, rmax: int = 128) -> None:
        self.hazard = hazard
        self.rmax = rmax
        # run-length posterior; index r = run length in samples
        self.p = np.zeros(rmax)
        self.p[0] = 1.0
        # NIG hyperparameters per run length (priors reflect z ~ N(0,1))
        self.mu = np.zeros(rmax)
        self.kappa = np.ones(rmax)
        self.alpha = np.ones(rmax)
        self.beta = np.ones(rmax)

    def update(self, z: float) -> None:
        if not np.isfinite(z):
            return
        n = self.rmax
        # Student-t predictive per run length
        df = 2 * self.alpha
        scale = np.sqrt(self.beta * (self.kappa + 1) / (self.alpha * self.kappa))
        pred = stats.t.pdf(z, df, loc=self.mu, scale=np.maximum(scale, 1e-9))
        growth = self.p * pred * (1 - self.hazard)
        cp = float(np.sum(self.p * pred) * self.hazard)
        new_p = np.empty(n)
        new_p[0] = cp
        new_p[1:] = growth[:-1]
        new_p[-1] += growth[-1]  # mass at the truncation boundary stays put
        total = new_p.sum()
        self.p = new_p / total if total > 0 else new_p

        # posterior parameter updates, shifted by one run length
        mu_new = np.empty(n)
        kappa_new = np.empty(n)
        alpha_new = np.empty(n)
        beta_new = np.empty(n)
        mu_new[0], kappa_new[0], alpha_new[0], beta_new[0] = 0.0, 1.0, 1.0, 1.0
        mu_new[1:] = (self.kappa[:-1] * self.mu[:-1] + z) / (self.kappa[:-1] + 1)
        kappa_new[1:] = self.kappa[:-1] + 1
        alpha_new[1:] = self.alpha[:-1] + 0.5
        beta_new[1:] = self.beta[:-1] + 0.5 * self.kappa[:-1] * (z - self.mu[:-1]) ** 2 / (
            self.kappa[:-1] + 1
        )
        self.mu, self.kappa, self.alpha, self.beta = mu_new, kappa_new, alpha_new, beta_new

    @property
    def map_run_length(self) -> int:
        return int(np.argmax(self.p))

    def restarted_at(self, age: int, tol: int = 3) -> bool:
        """True when the most probable run length matches ``age`` samples --
        i.e. the process most likely restarted then."""
        if age >= self.rmax - 1:
            return False
        return abs(self.map_run_length - age) <= tol

    def state_dict(self) -> dict[str, Any]:
        return {
            "hazard": self.hazard,
            "rmax": self.rmax,
            "p": np.round(self.p, 8).tolist(),
            "mu": np.round(self.mu, 6).tolist(),
            "kappa": np.round(self.kappa, 6).tolist(),
            "alpha": np.round(self.alpha, 6).tolist(),
            "beta": np.round(self.beta, 6).tolist(),
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "Bocpd":
        b = cls(d["hazard"], d["rmax"])
        b.p = np.array(d["p"])
        b.mu = np.array(d["mu"])
        b.kappa = np.array(d["kappa"])
        b.alpha = np.array(d["alpha"])
        b.beta = np.array(d["beta"])
        return b
