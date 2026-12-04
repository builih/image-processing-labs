"""ECE 60141 Lab 4: MAP reconstruction with non-Gaussian priors.

Functions only.  Run experiments from run_lab4.py, which imports this module.
All arithmetic is float64.  No loop over pixels anywhere.

forward, adjoint, load_pgm and load_kernel are imported from lab3.py, as the
Lab 4 ground rules allow.

Numerical note.  Equations (3), (4) and (14) are written with the factor
|Delta / (T sigma_x)|^(q - p).  Since q < p that exponent is negative, so the
factor diverges as Delta -> 0 even though every expression containing it has a
finite limit.  Writing

    u = |Delta / (T sigma_x)|^(q - p) = 1 / v,
    v = |Delta / (T sigma_x)|^(p - q),      p - q > 0,

and substituting gives the algebraically identical forms

    u / (1 + u)                -> 1 / (1 + v),
    u (q/p + u) / (1 + u)^2    -> (1 + (q/p) v) / (1 + v)^2,

in which v -> 0 as Delta -> 0 and nothing diverges.  Those are the forms
implemented below, so the Delta' = 0 case of equation (15) falls out of the
same expression as equation (14) rather than needing a separate branch.  |Delta|
is still floored at EPS inside the power, because d(v)/d(Delta) is infinite at
zero and torch.autograd would otherwise produce NaN there.
"""

import torch

from lab3 import adjoint, forward, load_kernel, load_pgm  # noqa: F401

# ---------------------------------------------------------------------------
# Neighborhood: the 8-point system of Lab 3, in the fixed order of the handout
# ---------------------------------------------------------------------------

NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1),
             (0, -1), (0, 1),
             (1, -1), (1, 0), (1, 1)]

B_WEIGHTS = [1 / 12, 1 / 6, 1 / 12,
             1 / 6, 1 / 6,
             1 / 12, 1 / 6, 1 / 12]

EPS = 1e-8          # floor on |Delta| inside the QGGMRF power

_B = torch.tensor(B_WEIGHTS, dtype=torch.float64).reshape(8, 1, 1)


# ---------------------------------------------------------------------------
# Step 2: the QGGMRF potential and its influence function
# ---------------------------------------------------------------------------

def _v_factor(delta, sigma_x, p, q, T):
    """Return v = |delta / (T sigma_x)|^(p - q), the stable reciprocal of the
    handout's u.  |delta| is floored at EPS so that autograd stays finite."""
    magnitude = delta.abs()
    scaled = magnitude.clamp(min=EPS) / (T * sigma_x)
    v = scaled ** (p - q)
    # At or below the floor, return the exact limit v = 0, so that
    # surrogate_weights reproduces equation (15) exactly rather than to within
    # the residual (EPS / (T sigma_x))^(p - q) left by the clamp alone.
    return torch.where(magnitude <= EPS, torch.zeros_like(v), v)


def rho(delta, sigma_x, p, q, T):
    """Return the QGGMRF potential of equation (3), elementwise.

    delta    float64 tensor of any shape
    returns  float64 tensor of the same shape
    """
    v = _v_factor(delta, sigma_x, p, q, T)
    return delta.abs() ** p / (p * sigma_x ** p * (1.0 + v))


def rho_prime(delta, sigma_x, p, q, T):
    """Return the QGGMRF influence function of equation (4), elementwise.

    delta    float64 tensor of any shape
    returns  float64 tensor of the same shape
    """
    v = _v_factor(delta, sigma_x, p, q, T)
    magnitude = delta.abs() ** (p - 1) / sigma_x ** p
    return magnitude * (1.0 + (q / p) * v) / (1.0 + v) ** 2 * torch.sign(delta)


def rho_quadratic(delta, sigma_x):
    """Return the Lab 3 quadratic potential of equation (2), elementwise."""
    return delta ** 2 / (2.0 * sigma_x ** 2)


def rho_quadratic_prime(delta, sigma_x):
    """Return the influence function of the quadratic potential, equation (2)."""
    return delta / sigma_x ** 2


# ---------------------------------------------------------------------------
# Step 5: the 8-plane neighbor representation
# ---------------------------------------------------------------------------

def neighbor_diffs(x):
    """Return the differences x[s] - x[r] for the 8 neighbor offsets.

    Plane i holds x minus x shifted by NEIGHBORS[i].  Entries whose neighbor
    falls outside the image are set to zero, and the matching entries of the
    mask are zero, so that a pair counts only when both pixels are inside.

    x        (H, W) float64 tensor
    returns  (diffs, valid), each (8, H, W), float64 and bool
    """
    h, w = x.shape
    padded = torch.nn.functional.pad(x[None, None], (1, 1, 1, 1))[0, 0]
    ones = torch.ones((h, w), dtype=torch.bool)
    inside = torch.nn.functional.pad(ones[None, None], (1, 1, 1, 1))[0, 0]

    diff_planes, valid_planes = [], []
    for di, dj in NEIGHBORS:                       # 8 offsets, not pixels
        shifted = padded[1 + di:1 + di + h, 1 + dj:1 + dj + w]
        ok = inside[1 + di:1 + di + h, 1 + dj:1 + dj + w]
        diff_planes.append((x - shifted) * ok.to(x.dtype))
        valid_planes.append(ok)
    return torch.stack(diff_planes), torch.stack(valid_planes)


# ---------------------------------------------------------------------------
# Step 4: the surrogate weights
# ---------------------------------------------------------------------------

def surrogate_weights(x, sigma_x, p, q, T):
    """Return the b_tilde coefficients of equations (14) and (15).

    Used inside optimal_step_size to form the surrogate Hessian.
    returns  (8, H, W) float64 tensor, zero where the pair is invalid
    """
    diffs, valid = neighbor_diffs(x)
    magnitude = diffs.abs().clamp(min=EPS) ** (p - 2)
    v = _v_factor(diffs, sigma_x, p, q, T)
    shape = (1.0 + (q / p) * v) / (1.0 + v) ** 2
    b_tilde = _B * magnitude * shape / (2.0 * sigma_x ** p)
    return b_tilde * valid.to(x.dtype)


# ---------------------------------------------------------------------------
# Step 5: the true cost, its gradient, and the exact surrogate step size
# ---------------------------------------------------------------------------

def true_cost(x, y, a, sigma_w, sigma_x, p, q, T):
    """Return the true cost f(x) of equation (1).

    Differentiable in x, so torch.autograd can take its gradient.  |x_s - x_r|
    is floored at EPS inside the QGGMRF power, and the neighbor validity mask
    is applied after rho so that floored border pairs contribute exactly zero.

    returns  float64 scalar tensor
    """
    residual = y - forward(x, a)
    data = (residual ** 2).sum() / (2.0 * sigma_w ** 2)

    diffs, valid = neighbor_diffs(x)
    potential = rho(diffs, sigma_x, p, q, T) * valid.to(x.dtype)
    prior = 0.5 * (_B * potential).sum()
    return data + prior


def true_gradient(x, y, a, sigma_w, sigma_x, p, q, T):
    """Return the gradient of the true cost, equation (16).

    Computed with torch.autograd.grad(true_cost(x, ...), x).  Equation (16) is
    the analytic form to check it against.

    returns  (H, W) float64 tensor
    """
    x_leaf = x.detach().clone().requires_grad_(True)
    return torch.autograd.grad(
        true_cost(x_leaf, y, a, sigma_w, sigma_x, p, q, T), x_leaf)[0]


def analytic_gradient(x, y, a, sigma_w, sigma_x, p, q, T):
    """Return the closed form of equation (16), for checking true_gradient.

    Not used by the algorithm.  Equation (16) sums rho' over the neighbors of
    each pixel; in the 8-plane representation that is the b-weighted sum of
    rho'(diffs) over the planes.

    returns  (H, W) float64 tensor
    """
    with torch.no_grad():
        residual = y - forward(x, a)
        data_term = -adjoint(residual, a) / sigma_w ** 2
        diffs, valid = neighbor_diffs(x)
        influence = rho_prime(diffs, sigma_x, p, q, T) * valid.to(x.dtype)
        prior_term = (_B * influence).sum(dim=0)
    return data_term + prior_term


def optimal_step_size(x, g, a, sigma_w, sigma_x, p, q, T):
    """Return the exact surrogate step size alpha* of equations (17)-(18).

    Builds the surrogate weights at x and uses one projection A g to form the
    denominator g^t H g.  The denominator uses only A g, the surrogate weights
    at x, and sigma_w; it does not use y.

    returns  float64 scalar tensor
    """
    with torch.no_grad():
        b_tilde = surrogate_weights(x, sigma_x, p, q, T)
        g_diffs, _ = neighbor_diffs(g)
        projected = forward(g, a)
        # equation (18); the double sum carries no factor of one half
        denominator = ((projected ** 2).sum() / sigma_w ** 2
                       + (b_tilde * g_diffs ** 2).sum())
        return (g * g).sum() / denominator


def reconstruct(y, a, sigma_w, sigma_x, p, q, T, num_iters, omega):
    """Steepest descent with the surrogate step size, starting at y.

    Each iteration: g = true_gradient(x); alpha = optimal_step_size(x, g);
    x = x - omega * alpha * g.

    returns  (x, cost_history), the final image and a list of the true cost
             after each iteration, of length num_iters + 1 whose first entry
             is f(y)
    """
    x = y.clone()
    with torch.no_grad():
        cost_history = [true_cost(x, y, a, sigma_w, sigma_x, p, q, T).item()]
    for _ in range(num_iters):
        g = true_gradient(x, y, a, sigma_w, sigma_x, p, q, T)
        alpha = optimal_step_size(x, g, a, sigma_w, sigma_x, p, q, T)
        x = x - omega * alpha * g
        with torch.no_grad():
            cost_history.append(
                true_cost(x, y, a, sigma_w, sigma_x, p, q, T).item())
    return x, cost_history
