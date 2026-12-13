"""ECE 60141 Lab 6: the EM algorithm for Gaussian mixtures.

Functions only.  Run experiments from run_lab6.py, which imports this module.

Parameters are always the three arrays of Step 1:
    weights      (M,)      the mixing probabilities pi_m
    means        (M, p)    the component means mu_m
    covariances  (M, p, p) the component covariances R_m

Two implementation requirements from Step 7 are honoured throughout:
the log likelihood (3) and the E-step (6) are computed in the log domain with
a log-sum-exp, and every covariance produced by the M-step (8) has EPS * I
added to it.
"""

import itertools

import numpy as np

EPS = 1e-6          # ridge added to each covariance in the M-step, Step 7


# ---------------------------------------------------------------------------
# Step 4: the data
# ---------------------------------------------------------------------------

TRUE_WEIGHTS = np.array([0.4, 0.4, 0.2])
TRUE_MEANS = np.array([[2.0, 2.0], [-2.0, -2.0], [5.5, 2.0]])
TRUE_COVARIANCES = np.array([[[1.0, 0.1], [0.1, 1.0]],
                             [[1.0, -0.1], [-0.1, 1.0]],
                             [[1.0, 0.2], [0.2, 0.5]]])


def generate_data(n_samples=500, seed=0, order="two_phase"):
    """Draw the Step 4 data set from the mixture of equations (9) and (10).

    Step 4 says "Draw each label x_n from pi, then draw y_n from
    N(mu_{x_n}, R_{x_n})", which admits two readings that consume the random
    stream differently and therefore produce different data:

      "two_phase"    draw all 500 labels in one call, then draw one sample per
                     label.  This is the default.
      "interleaved"  for each n, draw x_n and then y_n, alternating.

    The reading matters because Steps 8 and 10 initialize from "the first
    three" and "the first nine" sample vectors.  "two_phase" is the default
    because it is the only one that reproduces what Step 8 describes: a cost
    still visibly dropping at iteration 20 and a fit that is "usable" but not
    great.  Under "interleaved" the first three samples contain no
    representative of the third cluster at all, EM settles into a poor local
    maximum by iteration 10, and the hard labels disagree with the truth 61%
    of the time, which is not a usable fit.

    returns  (Y, x), shapes (n_samples, 2) and (n_samples,)
    """
    rng = np.random.default_rng(seed)
    if order == "two_phase":
        labels = rng.choice(len(TRUE_WEIGHTS), size=n_samples,
                            p=TRUE_WEIGHTS)
        samples = np.array([
            rng.multivariate_normal(TRUE_MEANS[m], TRUE_COVARIANCES[m])
            for m in labels])
        return samples, labels
    if order == "interleaved":
        labels = np.empty(n_samples, dtype=int)
        samples = np.empty((n_samples, TRUE_MEANS.shape[1]))
        for n in range(n_samples):
            m = rng.choice(len(TRUE_WEIGHTS), p=TRUE_WEIGHTS)
            labels[n] = m
            samples[n] = rng.multivariate_normal(TRUE_MEANS[m],
                                                 TRUE_COVARIANCES[m])
        return samples, labels
    raise ValueError(f"unknown order {order!r}")


# ---------------------------------------------------------------------------
# Log-domain helpers
# ---------------------------------------------------------------------------

def _logsumexp(a, axis=None):
    """Numerically stable log(sum(exp(a))), shifting by the maximum."""
    a_max = np.max(a, axis=axis, keepdims=True)
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True)) + a_max
    return np.squeeze(out, axis=axis) if axis is not None else out.reshape(())


def _log_gaussian(Y, means, covariances):
    """Return the (N, M) array of log p(y_n | theta_m) from equation (1).

    Uses a Cholesky factorization, so the quadratic form is a triangular solve
    and log|R_m| is twice the sum of the log diagonal, never a determinant.
    """
    n_samples, n_features = Y.shape
    n_components = means.shape[0]
    out = np.empty((n_samples, n_components))
    for m in range(n_components):
        chol = np.linalg.cholesky(covariances[m])
        deviation = Y - means[m]                           # (N, p)
        solved = np.linalg.solve(chol, deviation.T)        # (p, N)
        quadratic = np.sum(solved ** 2, axis=0)            # (N,)
        log_det = 2.0 * np.sum(np.log(np.diag(chol)))
        out[:, m] = -0.5 * (n_features * np.log(2.0 * np.pi)
                            + log_det + quadratic)
    return out


def _log_weighted(Y, weights, means, covariances):
    """Return the (N, M) array of log(pi_m) + log p(y_n | theta_m)."""
    with np.errstate(divide="ignore"):
        log_weights = np.log(weights)
    return log_weights[None, :] + _log_gaussian(Y, means, covariances)


# ---------------------------------------------------------------------------
# Step 6: the four functions
# ---------------------------------------------------------------------------

def e_step(Y, weights, means, covariances):
    """Return the posterior class probabilities P_{n,m} of equation (6).

    Y            (N, p)
    weights      (M,)
    means        (M, p)
    covariances  (M, p, p)
    returns      P, shape (N, M), with every row summing to one

    The numerator and denominator of (6) are formed in the log domain and
    subtracted, so a sample far from every component mean gives a well-defined
    posterior instead of 0/0.
    """
    log_joint = _log_weighted(Y, weights, means, covariances)
    log_norm = _logsumexp(log_joint, axis=1)               # (N,)
    return np.exp(log_joint - log_norm[:, None])


def m_step(Y, P):
    """Return the updated parameters of equation (8).

    Forms the expected sufficient statistics (7) from the soft assignments and
    applies the labeled ML formulas (5) to them.  EPS * I is added to each
    covariance, as Step 7 requires.

    Y        (N, p)
    P        (N, M), the soft assignments
    returns  (weights, means, covariances) of shapes (M,), (M, p), (M, p, p)
    """
    n_samples, n_features = Y.shape
    n_bar = P.sum(axis=0)                                  # (M,)   eq (7)
    b_bar = P.T @ Y                                        # (M, p) eq (7)
    s_bar = np.einsum("nm,ni,nj->mij", P, Y, Y)            # (M,p,p) eq (7)

    weights = n_bar / n_samples                            # eq (8)
    means = b_bar / n_bar[:, None]                         # eq (8)
    covariances = (s_bar / n_bar[:, None, None]
                   - (b_bar[:, :, None] * b_bar[:, None, :])
                   / (n_bar[:, None, None] ** 2))          # eq (8)
    covariances = covariances + EPS * np.eye(n_features)[None, :, :]
    return weights, means, covariances


def log_likelihood(Y, weights, means, covariances):
    """Return the log likelihood of equation (3) as a float.

    Computed as sum_n logsumexp_m (log pi_m + log p(y_n | theta_m)).
    """
    log_joint = _log_weighted(Y, weights, means, covariances)
    return float(np.sum(_logsumexp(log_joint, axis=1)))


def run_em(Y, weights, means, covariances, num_iterations):
    """Run num_iterations of E-step followed by M-step.

    returns  (weights, means, covariances, history) where history has
             num_iterations + 1 entries, the first being the log likelihood of
             the parameters passed in and the rest recorded after each
             iteration, exactly as the Step 6 pseudocode prescribes.
    """
    history = [log_likelihood(Y, weights, means, covariances)]
    for _ in range(num_iterations):
        posteriors = e_step(Y, weights, means, covariances)
        weights, means, covariances = m_step(Y, posteriors)
        history.append(log_likelihood(Y, weights, means, covariances))
    return weights, means, covariances, history


# ---------------------------------------------------------------------------
# Step 10: order estimation
# ---------------------------------------------------------------------------

def num_parameters(n_components, n_features):
    """Return L(M) of equation (13)."""
    per = 1 + n_features + (n_features + 1) * n_features // 2
    return n_components * per - 1


def mdl_penalty(n_samples, n_components, n_features):
    """Return the constant half L(M) log(N p) term of equation (12)."""
    return 0.5 * num_parameters(n_components, n_features) \
        * np.log(n_samples * n_features)


def mdl(Y, weights, means, covariances):
    """Return the MDL value of equations (12) and (13) as a float."""
    n_samples, n_features = Y.shape
    return (-log_likelihood(Y, weights, means, covariances)
            + mdl_penalty(n_samples, len(weights), n_features))


def merge_closest(Y, weights, means, covariances):
    """Merge the pair minimizing the distance (14) using (15) and (16).

    Y        (N, p), used only for N
    returns  the order M-1 (weights, means, covariances), with the merged
             component first and the untouched components after it
    """
    n_samples = Y.shape[0]
    n_components = len(weights)
    best = None
    for l, m in itertools.combinations(range(n_components), 2):
        w_merged, mu_merged, r_merged = _merge_pair(
            l, m, weights, means, covariances)
        distance = (n_samples * weights[l] / 2.0
                    * (_logdet(r_merged) - _logdet(covariances[l]))
                    + n_samples * weights[m] / 2.0
                    * (_logdet(r_merged) - _logdet(covariances[m])))   # (14)
        if best is None or distance < best[0]:
            best = (distance, l, m, w_merged, mu_merged, r_merged)

    _, l, m, w_merged, mu_merged, r_merged = best
    keep = [k for k in range(n_components) if k not in (l, m)]
    new_weights = np.concatenate([[w_merged], weights[keep]])
    new_means = np.concatenate([mu_merged[None, :], means[keep]])
    new_covariances = np.concatenate([r_merged[None, :, :],
                                      covariances[keep]])
    return new_weights, new_means, new_covariances


def _logdet(matrix):
    """Return log|matrix| via Cholesky, for a positive definite matrix."""
    return 2.0 * np.sum(np.log(np.diag(np.linalg.cholesky(matrix))))


def _merge_pair(l, m, weights, means, covariances):
    """Return the merged component of equations (15) and (16)."""
    w = weights[l] + weights[m]                                       # (15)
    mu = (weights[l] * means[l] + weights[m] * means[m]) / w          # (15)
    dev_l = (means[l] - mu)[:, None]
    dev_m = (means[m] - mu)[:, None]
    r = (weights[l] * (covariances[l] + dev_l @ dev_l.T)
         + weights[m] * (covariances[m] + dev_m @ dev_m.T)) / w       # (16)
    return w, mu, r


def estimate_order(Y, max_order, initial_means, num_iterations):
    """Search for the order by running EM then merging, from max_order to 1.

    Initializes pi to a uniform vector and every covariance to the identity,
    with the means given.  At each order it runs EM, records the MDL, then
    merges the closest pair to initialize the next lower order.

    returns  a dict with
      "orders"  : {M: {"mdl", "weights", "means", "covariances",
                       "log_likelihood"}}
      "trace"   : list of (cumulative_iteration, mdl_value, kind) where kind
                  is "em" or "merge", for the D11 plot
      "best"    : the M minimizing MDL
    """
    n_samples, n_features = Y.shape
    weights = np.full(max_order, 1.0 / max_order)
    means = np.array(initial_means, dtype=float)
    covariances = np.tile(np.eye(n_features), (max_order, 1, 1))

    orders, trace, cumulative = {}, [], 0
    for n_components in range(max_order, 0, -1):
        weights, means, covariances, history = run_em(
            Y, weights, means, covariances, num_iterations)
        penalty = mdl_penalty(n_samples, n_components, n_features)
        for step, value in enumerate(history[1:], start=1):
            cumulative += 1
            trace.append((cumulative, -value + penalty, "em"))
        orders[n_components] = {
            "mdl": -history[-1] + penalty,
            "log_likelihood": history[-1],
            "weights": weights.copy(), "means": means.copy(),
            "covariances": covariances.copy()}
        if n_components > 1:
            weights, means, covariances = merge_closest(
                Y, weights, means, covariances)
            merged_penalty = mdl_penalty(n_samples, n_components - 1,
                                         n_features)
            trace.append((cumulative,
                          -log_likelihood(Y, weights, means, covariances)
                          + merged_penalty, "merge"))
    best = min(orders, key=lambda k: orders[k]["mdl"])
    return {"orders": orders, "trace": trace, "best": best}


# ---------------------------------------------------------------------------
# Helpers used by the experiments, not by the algorithm
# ---------------------------------------------------------------------------

def best_permutation(estimated_means, true_means):
    """Return the one-to-one pairing of estimated to true components that
    minimizes the total distance between paired means, as Step 8 requires.

    returns  a tuple perm with perm[j] = the estimated index paired to true j
    """
    n_components = len(true_means)
    return min(itertools.permutations(range(n_components)),
               key=lambda p: sum(
                   np.linalg.norm(estimated_means[p[j]] - true_means[j])
                   for j in range(n_components)))


def hard_labels(P):
    """Return argmax_m P_{n,m}, the most probable component of each sample."""
    return np.argmax(P, axis=1)
