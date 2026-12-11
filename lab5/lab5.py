"""ECE 60141 Lab 5: MAP reconstruction with plug-and-play.

Functions only.  Run experiments from run_lab5.py, which imports this module.
All arithmetic is float64.  No loop over pixels anywhere.

forward, adjoint and load_pgm are imported from lab3.py, as the ground rules
allow.  Step 8 of the handout invites reusing the Lab 4 QGGMRF code, so the
potential rho, its influence function rho_prime, the 8-plane neighbor
representation and the surrogate weights are taken from lab4.py rather than
written again.

Four sigmas, four jobs:
    sigma_w   noise standard deviation in the data, and the level f assumes
    sigma_x   scale of the QGGMRF prior               (a model parameter)
    sigma_p   forward-model proximal parameter, used by F   (an algorithm knob)
    sigma_n   noise level the denoiser assumes, used by H   (an algorithm knob)
"""

import torch

import lab4
from lab3 import adjoint, forward, load_pgm  # noqa: F401


# ---------------------------------------------------------------------------
# Module 2: the forward model proximal map, by FFT
# ---------------------------------------------------------------------------

def kernel_dft(a, shape):
    """Return the DFT of the blur kernel, sized to the image.

    Embed the odd-sized kernel in a zero array of the image shape and roll it
    so the kernel center lands at index (0,0).  Then
    ifft2(fft2(u) * a_hat).real equals forward(u, a) from Lab 3, and
    ifft2(a_hat.conj() * fft2(u)).real equals adjoint(u, a).

    a        (Ka, Kb) float64 tensor, odd sized
    shape    (H, W), the image shape
    returns  (H, W) complex128 tensor
    """
    ka, kb = a.shape
    ac = torch.zeros(shape, dtype=a.dtype)
    ac[:ka, :kb] = a
    ac = torch.roll(ac, shifts=(-(ka // 2), -(kb // 2)), dims=(0, 1))
    return torch.fft.fft2(ac)


def prox_data(v, y, a_hat, sigma_w, sigma_p):
    """Return F(v), the proximal map of the forward model term.

    Uses the update form F(v) = v + M^{-1} (1/sigma_w^2) A^t (y - A v), with
    M = (1/sigma_w^2) A^t A + (1/sigma_p^2) I, entirely in the DFT domain.

    v        (H, W) float64 tensor, the anchor point
    y        (H, W) float64 tensor, the measured data
    a_hat    (H, W) complex128 tensor from kernel_dft
    sigma_w  float, the noise standard deviation
    sigma_p  float, the forward-model proximal parameter
    returns  (H, W) float64 tensor
    """
    denom = a_hat.abs() ** 2 / sigma_w ** 2 + 1.0 / sigma_p ** 2   # M in the DFT
    av = torch.fft.ifft2(a_hat * torch.fft.fft2(v)).real           # A v
    resid_hat = torch.fft.fft2(y - av)                             # DFT(y - A v)
    corr = torch.fft.ifft2(a_hat.conj() * resid_hat
                           / sigma_w ** 2 / denom).real
    return v + corr


# ---------------------------------------------------------------------------
# Module 3: the QGGMRF MAP denoiser, equation (7)
# ---------------------------------------------------------------------------

def qggmrf_prior_grad(x, sigma_x, p, q, T):
    """Return the gradient of the QGGMRF prior term of equation (7).

    At pixel s this is sum_{r in ds} b_{s,r} rho'(x_s - x_r), computed over the
    8 neighbor planes of Lab 4.

    x        (H, W) float64 tensor
    returns  (H, W) float64 tensor
    """
    diffs, valid = lab4.neighbor_diffs(x)
    influence = lab4.rho_prime(diffs, sigma_x, p, q, T) * valid.to(x.dtype)
    return (lab4._B * influence).sum(dim=0)


def qggmrf_prox_cost(x, v, sigma_n, sigma_x, p, q, T):
    """Return the objective minimized by H, the bracket of equation (7).

    sum_{pairs} b_{s,r} rho(x_s - x_r) + ||x - v||^2 / (2 sigma_n^2).

    returns  float64 scalar tensor
    """
    diffs, valid = lab4.neighbor_diffs(x)
    potential = lab4.rho(diffs, sigma_x, p, q, T) * valid.to(x.dtype)
    prior = 0.5 * (lab4._B * potential).sum()
    return prior + ((x - v) ** 2).sum() / (2.0 * sigma_n ** 2)


def _qggmrf_prox_descend(v, x0, sigma_n, sigma_x, p, q, T, num_iters):
    """Minimize the equation (7) objective by Lab 4's surrogate steepest
    descent, starting from x0 rather than from the anchor.

    Separating the starting point from the anchor is what makes the warm start
    of Step 10 possible: pnp_qggmrf_map passes the previous iteration's output
    as x0 while the anchor v changes every iteration.

    returns  (H, W) float64 tensor
    """
    x = x0.clone()
    for _ in range(num_iters):
        # gradient of the equation (7) objective
        g = (x - v) / sigma_n ** 2 + qggmrf_prior_grad(x, sigma_x, p, q, T)
        # exact step size for the Lab 4 surrogate, with A = I in the data term
        b_tilde = lab4.surrogate_weights(x, sigma_x, p, q, T)
        g_diffs, _ = lab4.neighbor_diffs(g)
        denom = (g * g).sum() / sigma_n ** 2 + (b_tilde * g_diffs ** 2).sum()
        x = x - ((g * g).sum() / denom) * g
    return x


def denoise_qggmrf(v, sigma_n, sigma_x, p, q, T, num_iters):
    """Return H(v), the MAP denoiser of equation (7).

    v          (H, W) float64 tensor, the noisy image (the anchor)
    sigma_n    float, the noise level the denoiser assumes
    sigma_x    float, the prior scale
    p, q, T    floats, the QGGMRF parameters of equation (8)
    num_iters  int, outer majorization iterations
    returns    (H, W) float64 tensor
    """
    return _qggmrf_prox_descend(v, v, sigma_n, sigma_x, p, q, T, num_iters)


# ---------------------------------------------------------------------------
# Module 1: the PnP-ADMM loop
# ---------------------------------------------------------------------------

def pnp_admm(y, a_hat, denoiser, sigma_w, sigma_p, num_iters):
    """Run the PnP-ADMM loop of Step 3.

    y          (H, W) float64 tensor, the measured data
    a_hat      (H, W) complex128 tensor from kernel_dft
    denoiser   a function taking one (H, W) tensor and returning one, which
               plays the role of H.  Its own noise level sigma_n is baked in
               (build it as, e.g., lambda z: denoise_qggmrf(z, sigma_n, ...)).
    sigma_w    float, the noise standard deviation
    sigma_p    float, the forward-model proximal parameter (used by F)
    num_iters  int
    returns    (x, history), the final image and a list of the values of
               ||x - v|| / ||x|| at each iteration
    """
    u = torch.zeros_like(y)
    v = y.clone()
    x = y.clone()
    history = []
    for _ in range(num_iters):
        x = prox_data(v - u, y, a_hat, sigma_w, sigma_p)
        v = denoiser(x + u)
        u = u + (x - v)
        history.append((torch.linalg.norm(x - v)
                        / torch.linalg.norm(x)).item())
    return x, history


def pnp_qggmrf_map(y, a_hat, sigma_w, sigma_p, sigma_n, sigma_x, p, q, T,
                   num_iters, inner_iters):
    """Run PnP-ADMM whose denoiser is the QGGMRF proximal map.

    F uses sigma_p; the QGGMRF proximal map H uses sigma_n, and its inner solve
    is warm-started from the previous iteration's output.  When
    sigma_n = sigma_p the two proximal maps share one penalty and the
    equilibrium is the Lab 4 MAP estimate.  When they differ, the equilibrium
    minimizes f(x) + (sigma_n^2 / sigma_p^2) h(x), a reweighted balance.

    y            (H, W) float64 tensor, the measured data
    a_hat        (H, W) complex128 tensor from kernel_dft
    sigma_w      float, the noise standard deviation
    sigma_p      float, the forward-model proximal parameter (F)
    sigma_n      float, the denoiser proximal parameter (H)
    sigma_x      float, the QGGMRF prior scale (the Lab 4 value)
    p, q, T      floats, the QGGMRF parameters
    num_iters    int, outer PnP iterations
    inner_iters  int, steepest-descent iterations inside the QGGMRF prox
    returns      (x, history), the final image and the list of
                 ||x - v|| / ||x|| at each iteration
    """
    u = torch.zeros_like(y)
    v = y.clone()
    x = y.clone()
    warm = y.clone()          # carried across iterations: the warm start
    history = []
    for _ in range(num_iters):
        x = prox_data(v - u, y, a_hat, sigma_w, sigma_p)
        warm = _qggmrf_prox_descend(x + u, warm, sigma_n, sigma_x, p, q, T,
                                    inner_iters)
        v = warm
        u = u + (x - v)
        history.append((torch.linalg.norm(x - v)
                        / torch.linalg.norm(x)).item())
    return x, history


# ---------------------------------------------------------------------------
# Module 4: the pretrained deep denoiser
# ---------------------------------------------------------------------------

_DRUNET = None


def load_drunet():
    """Load the pretrained grayscale DRUNet once and cache it.

    Loaded lazily rather than at import time so that this module imports
    without a network connection; only the DRUNet experiments need it.  The
    labs run in float64, so the model is forced to float32 with .float(),
    otherwise its weights load as float64 and the noise-level channel will not
    match the input.

    returns  the cached eval-mode DRUNet
    """
    global _DRUNET
    if _DRUNET is None:
        import deepinv as dinv
        _DRUNET = dinv.models.DRUNet(in_channels=1, out_channels=1,
                                     pretrained="download").float().eval()
    return _DRUNET


def denoise_dnn(v, sigma_n):
    """Return a DRUNet denoising of v, as an agent for pnp_admm.

    v        (H, W) float64 tensor in [0, 1], the noisy image
    sigma_n  float, the noise level the denoiser assumes, on the [0, 1] scale
    returns  (H, W) float64 tensor
    """
    model = load_drunet()
    with torch.no_grad():
        out = model(v.to(torch.float32)[None, None], float(sigma_n))
    return out[0, 0].to(torch.float64)


# ---------------------------------------------------------------------------
# Module 5: proximal-gradient PnP (optional)
# ---------------------------------------------------------------------------

def pnp_prox_grad(y, a_hat, denoiser, sigma_w, sigma_p, num_iters):
    """Run proximal-gradient PnP: a gradient step on the data term, then denoise.

    Each iteration applies equation (11),
        grad_f = (1 / sigma_w**2) * A^t (A x - y)
        x      = denoiser( x - sigma_p**2 * grad_f ),
    with A and A^t applied in the DFT domain through a_hat.  There is no
    proximal map for F and no linear solve.

    y          (H, W) float64 tensor, the measured data
    a_hat      (H, W) complex128 tensor from kernel_dft
    denoiser   denoise_{sigma_n}: a function taking one (H, W) tensor and
               returning one, the denoiser at its assumed noise std sigma_n;
               it plays the role of the proximal map H
    sigma_w    float, the noise level in the data term
    sigma_p    float, the forward-model proximal parameter; the gradient step
               size is sigma_p**2
    num_iters  int
    returns    (x, history), the final image and the list of
               ||x - x_prev|| / ||x|| at each iteration
    """
    x = y.clone()
    history = []
    for _ in range(num_iters):
        x_prev = x
        ax = torch.fft.ifft2(a_hat * torch.fft.fft2(x_prev)).real
        grad_f = torch.fft.ifft2(
            a_hat.conj() * torch.fft.fft2(ax - y)).real / sigma_w ** 2
        x = denoiser(x_prev - sigma_p ** 2 * grad_f)
        history.append((torch.linalg.norm(x - x_prev)
                        / torch.linalg.norm(x)).item())
    return x, history
