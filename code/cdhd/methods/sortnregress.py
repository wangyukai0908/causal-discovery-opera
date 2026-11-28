"""Var-SortnRegress (Reisach et al., 2021): a deliberately naive baseline that
orders variables by marginal variance and regresses each on its predecessors
with LassoLarsIC(BIC). It exposes how much a benchmark rewards varsortability."""
import numpy as np
from sklearn.linear_model import LinearRegression, LassoLarsIC


def sortnregress(X, w_threshold=0.0):
    n, d = X.shape
    order = np.argsort(np.var(X, axis=0))
    W = np.zeros((d, d))
    for i in range(1, d):
        target = order[i]
        cov = order[:i]
        lr = LinearRegression().fit(X[:, cov], X[:, target])
        w_ols = np.abs(lr.coef_) + 1e-12
        # LassoLarsIC cannot estimate sigma^2 when n_samples <= n_features + intercept.
        # Same fallback as opera.regress_on_order: use OLS in the underdetermined regime.
        if len(cov) >= n - 2:
            W[cov, target] = lr.coef_
            continue
        ll = LassoLarsIC(criterion='bic').fit(X[:, cov] * w_ols, X[:, target])
        W[cov, target] = ll.coef_ * w_ols
    W[np.abs(W) <= w_threshold] = 0
    return W
