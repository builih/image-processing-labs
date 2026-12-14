"""Lab 7: Stochastic Sampling.

Gibbs and Metropolis samplers for the GMRF prior of Lab 3, the QGGMRF prior
of Lab 4, and the denoising posterior that combines the GMRF prior with a
Gaussian data term.

Everything is float64 and no function loops over pixels.  The four-colour
scheme of Step 3 makes that possible: pixels are coloured by the parity of
their row and column index,

    0 1 0 1
    2 3 2 3
    0 1 0 1
    2 3 2 3

so that two pixels of the same colour differ by an even number of rows and an
even number of columns and are therefore never 8-neighbours.  Every pixel of
one colour can be updated in one array operation, and four of those make a
sweep.  Two colours would NOT do: the diagonal neighbours of a pixel land on
the same checkerboard square as the pixel itself.

Equation numbers refer to the Lab 7 handout.
"""

import torch
import torch.nn.functional as F

# The 3 by 3 array g of noncausal prediction coefficients, 8-point
# neighbourhood, the same array as Lab 3.  The entries sum to one, so that
# c_s = 1 for an interior pixel and less along an edge.
G = torch.tensor(
    [[1.0 / 12, 1.0 / 6, 1.0 / 12],
     [1.0 / 6, 0.0, 1.0 / 6],
     [1.0 / 12, 1.0 / 6, 1.0 / 12]],
    dtype=torch.float64,
)

# The eight neighbour offsets (di, dj), in the order they appear in G.
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1), (0, 1),
              (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------------------
# Neighbourhood helpers
# ---------------------------------------------------------------------------

def neighbor_stats(x):
    """Return the neighbor sums and neighbor weights of the GMRF prior.

    Uses the fixed 3 x 3 array g and the 8-point neighborhood of Lab 3,
    with zero padding, so that pixels on the boundary have fewer
    neighbors.

    x (H, W) float64 tensor
    returns (nbr_sum, c), each (H, W) float64, where
        nbr_sum[s] = sum over r in ds of g[s-r] x[r]
        c[s] = sum over r in ds of g[s-r]
    """
    kernel = G.to(dtype=x.dtype, device=x.device)[None, None]
    nbr_sum = F.conv2d(x[None, None], kernel, padding=1)[0, 0]
    c = F.conv2d(torch.ones_like(x)[None, None], kernel, padding=1)[0, 0]
    return nbr_sum, c


def colour_masks(shape, device=None):
    """Return the four parity masks of Step 3.

    Colour of pixel (i, j) is 2 * (i mod 2) + (j mod 2), giving the pattern
    0 1 / 2 3 repeated over the lattice.

    shape    (H, W)
    returns  list of four (H, W) bool tensors, disjoint and covering
    """
    height, width = shape
    rows = torch.arange(height, device=device)[:, None]
    cols = torch.arange(width, device=device)[None, :]
    colour = 2 * (rows % 2) + (cols % 2)
    return [colour == k for k in range(4)]


def _shift(x, offset):
    """Return (neighbour_value, valid) for one neighbour offset.

    neighbour_value[i, j] is x[i + di, j + dj] where it exists, and zero
    where it does not; valid[i, j] says which is which.  Zero padding
    implements the convention that a pair {s, r} counts only when both
    pixels lie inside the image.

    x        (H, W) float64 tensor
    offset   (di, dj)
    returns  (shifted, valid), (H, W) float64 and (H, W) float64
    """
    di, dj = offset
    height, width = x.shape
    padded = F.pad(x[None, None], (1, 1, 1, 1))[0, 0]
    ones = F.pad(torch.ones_like(x)[None, None], (1, 1, 1, 1))[0, 0]
    rows = slice(1 + di, 1 + di + height)
    cols = slice(1 + dj, 1 + dj + width)
    return padded[rows, cols], ones[rows, cols]


# ---------------------------------------------------------------------------
# Energies
# ---------------------------------------------------------------------------

def gmrf_energy(x, sigma_x):
    """Return the GMRF energy u(x) of equation (1).

    The sum in (1) is over unordered pairs, so the sum over each pixel and
    each of its neighbours counts every pair twice and is halved.

    x        (H, W) float64 tensor
    sigma_x  float
    returns  float64 scalar tensor
    """
    total = torch.zeros((), dtype=x.dtype, device=x.device)
    for offset in NEIGHBOURS:
        neighbour, valid = _shift(x, offset)
        weight = G[offset[0] + 1, offset[1] + 1].to(x.dtype)
        total = total + weight * (valid * (x - neighbour) ** 2).sum()
    return total / (2.0 * sigma_x ** 2) / 2.0


def rho(delta, sigma_x, p, q, T):
    """Return the QGGMRF potential of equation (4), elementwise.

    rho(D) = |D|^p / (p sigma_x^p) * (v / (1 + v)),  v = |D / (T sigma_x)|^(q-p)

    delta    float64 tensor of any shape
    returns  float64 tensor of the same shape
    """
    magnitude = delta.abs()
    v = (magnitude / (T * sigma_x)) ** (q - p)
    return magnitude ** p / (p * sigma_x ** p) * (v / (1.0 + v))


def qggmrf_energy(x, sigma_x, p, q, T):
    """Return the QGGMRF energy u(x) of equation (3).

    As in gmrf_energy, the double sum counts every pair twice and is halved.

    x        (H, W) float64 tensor
    returns  float64 scalar tensor
    """
    total = torch.zeros((), dtype=x.dtype, device=x.device)
    for offset in NEIGHBOURS:
        neighbour, valid = _shift(x, offset)
        weight = G[offset[0] + 1, offset[1] + 1].to(x.dtype)
        total = total + weight * (valid * rho(x - neighbour,
                                              sigma_x, p, q, T)).sum()
    return total / 2.0


def posterior_energy(x, y, sigma_w, sigma_x):
    """Return the posterior energy u(x) of equation (8).

    x, y     (H, W) float64 tensors
    returns  float64 scalar tensor
    """
    return ((y - x) ** 2).sum() / (2.0 * sigma_w ** 2) \
        + gmrf_energy(x, sigma_x)


# ---------------------------------------------------------------------------
# Module 1: the Gibbs sampler for the GMRF prior
# ---------------------------------------------------------------------------

def gibbs_sweep_gmrf(x, sigma_x):
    """Run one Gibbs sweep for the GMRF prior of equation (1).

    Updates all four color classes in turn, each as one array operation,
    drawing each pixel from the conditional of equation (2).

    x (H, W) float64 tensor, the current sample
    sigma_x float
    returns (H, W) float64 tensor, the sample after one sweep
    """
    x = x.clone()
    for mask in colour_masks(x.shape, x.device):
        nbr_sum, c = neighbor_stats(x)
        mean = nbr_sum / c
        std = sigma_x / c.sqrt()
        draw = mean + std * torch.randn(x.shape, dtype=x.dtype,
                                        device=x.device)
        x = torch.where(mask, draw, x)
    return x


# ---------------------------------------------------------------------------
# Module 2: the Metropolis sampler for the QGGMRF prior
# ---------------------------------------------------------------------------

def qggmrf_delta_energy(x, w, sigma_x, p, q, T):
    """Return the per-pixel energy change of equation (7).

    Computes, for every pixel s at once, the change in the QGGMRF energy
    of equation (3) that would result from replacing x[s] by w[s] with
    every other pixel held at its value in x.

    x, w (H, W) float64 tensors, current and proposed values
    returns (H, W) float64 tensor
    """
    delta_energy = torch.zeros_like(x)
    for offset in NEIGHBOURS:
        neighbour, valid = _shift(x, offset)
        weight = G[offset[0] + 1, offset[1] + 1].to(x.dtype)
        change = rho(w - neighbour, sigma_x, p, q, T) \
            - rho(x - neighbour, sigma_x, p, q, T)
        delta_energy = delta_energy + weight * valid * change
    return delta_energy


def metropolis_sweep_qggmrf(x, sigma_x, p, q, T, sigma_prop):
    """Run one coordinatewise Metropolis sweep for the QGGMRF prior.

    Updates all four color classes in turn. For each class, proposes
    with equation (5), scores with equation (7), and accepts with
    equation (6).

    x (H, W) float64 tensor, the current sample
    sigma_prop float, the standard deviation of the proposal
    returns (x_new, accept_rate), the sample after one sweep and the
    fraction of the pixels whose proposal was accepted
    """
    x = x.clone()
    accepted = 0
    for mask in colour_masks(x.shape, x.device):
        noise = sigma_prop * torch.randn(x.shape, dtype=x.dtype,
                                         device=x.device)
        # Pixels outside the class keep their current value, so that the
        # energy change of equation (7) is evaluated with every other pixel
        # held at its value in x, exactly as the docstring of
        # qggmrf_delta_energy requires.
        w = torch.where(mask, x + noise, x)
        delta_energy = qggmrf_delta_energy(x, w, sigma_x, p, q, T)
        alpha = torch.clamp(torch.exp(-delta_energy), max=1.0)
        draw = torch.rand(x.shape, dtype=x.dtype, device=x.device)
        accept = (draw < alpha) & mask
        x = torch.where(accept, w, x)
        accepted += int(accept.sum().item())
    return x, accepted / float(x.numel())


# ---------------------------------------------------------------------------
# Module 3: the Gibbs sampler for the denoising posterior
# ---------------------------------------------------------------------------

def gibbs_sweep_posterior(x, y, sigma_w, sigma_x):
    """Run one Gibbs sweep for the denoising posterior of equation (8).

    Updates all four color classes in turn, drawing each pixel from the
    conditional of equation (9).

    x (H, W) float64 tensor, the current sample
    y (H, W) float64 tensor, the noisy data
    returns (H, W) float64 tensor
    """
    x = x.clone()
    for mask in colour_masks(x.shape, x.device):
        nbr_sum, c = neighbor_stats(x)
        precision = 1.0 / sigma_w ** 2 + c / sigma_x ** 2
        mean = (y / sigma_w ** 2 + nbr_sum / sigma_x ** 2) / precision
        std = precision.rsqrt()
        draw = mean + std * torch.randn(x.shape, dtype=x.dtype,
                                        device=x.device)
        x = torch.where(mask, draw, x)
    return x


def posterior_statistics(y, sigma_w, sigma_x, num_burn, num_keep, x_init=None):
    """Sample the posterior and accumulate its first two moments.

    Runs num_burn sweeps and discards them, then runs num_keep more,
    accumulating the pixelwise mean and standard deviation over the kept
    sweeps.

    y        (H, W) float64 tensor, the noisy data
    num_burn, num_keep  ints
    x_init   (H, W) float64 tensor or None; the chain starts from y when
             None, which is the start used in Task 7a
    returns (mean, std, energy_history), two (H, W) float64 tensors and
    a list of length num_burn + num_keep
    """
    x = y.clone() if x_init is None else x_init.clone()
    energy_history = []

    for _ in range(num_burn):
        x = gibbs_sweep_posterior(x, y, sigma_w, sigma_x)
        energy_history.append(posterior_energy(x, y, sigma_w,
                                               sigma_x).item())

    total = torch.zeros_like(y)
    total_square = torch.zeros_like(y)
    for _ in range(num_keep):
        x = gibbs_sweep_posterior(x, y, sigma_w, sigma_x)
        energy_history.append(posterior_energy(x, y, sigma_w,
                                               sigma_x).item())
        total = total + x
        total_square = total_square + x ** 2

    mean = total / num_keep
    variance = torch.clamp(total_square / num_keep - mean ** 2, min=0.0)
    return mean, variance.sqrt(), energy_history


# ---------------------------------------------------------------------------
# Small utilities used by the experiment script
# ---------------------------------------------------------------------------

def rmse(x, reference):
    """Return the root mean squared error between two images."""
    return float(((x - reference) ** 2).mean().sqrt().item())


def sample_gmrf(shape, sigma_x, num_sweeps, x_init=None, record_mean=False):
    """Run num_sweeps Gibbs sweeps of the GMRF prior from x = 0.

    shape        (H, W)
    record_mean  when True also return the whole-image mean and the standard
                 deviation of x - mean(x) after every sweep
    returns      x, or (x, means, spreads) when record_mean
    """
    x = torch.zeros(shape, dtype=torch.float64) if x_init is None \
        else x_init.clone()
    means, spreads = [], []
    for _ in range(num_sweeps):
        x = gibbs_sweep_gmrf(x, sigma_x)
        if record_mean:
            means.append(float(x.mean().item()))
            spreads.append(float((x - x.mean()).std().item()))
    if record_mean:
        return x, means, spreads
    return x


def sample_qggmrf(shape, sigma_x, p, q, T, sigma_prop, num_sweeps,
                  x_init=None):
    """Run num_sweeps Metropolis sweeps of the QGGMRF prior from x = 0.

    returns  (x, accept_rates, energies), the sample and two lists of
             length num_sweeps
    """
    x = torch.zeros(shape, dtype=torch.float64) if x_init is None \
        else x_init.clone()
    accept_rates, energies = [], []
    for _ in range(num_sweeps):
        x, rate = metropolis_sweep_qggmrf(x, sigma_x, p, q, T, sigma_prop)
        accept_rates.append(rate)
        energies.append(float(qggmrf_energy(x, sigma_x, p, q, T).item()))
    return x, accept_rates, energies
