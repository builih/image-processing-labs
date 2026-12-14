"""Lab 7 experiments.  Produces every figure, results.json and results.txt.

Run from this directory:   python3 run_lab7.py
"""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import lab3
import lab7

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
SEED = 0
SIDE = 256
SIGMA_X = 0.05                     # the baseline used in 3a, 3b, 6a, 6b, 7a
SIGMA_X_GRID = [0.05, 0.01, 0.2]   # Task 3a
SIGMA_W = 0.05                     # Step 7
P, Q, T = 1.2, 2.0, 0.1            # Step 4, as written on the Lab 7 page
SIGMA_PROP_GRID = [0.002, 0.02, 0.2]
SIGMA_PROP_EXTRA = 2.0   # beyond the three required, to show the large-width failure
KEEP_LONG = 4000         # supplementary long run for D7
MAP_ITERS = 200

FIGS = "figures"
os.makedirs(FIGS, exist_ok=True)
R = {}
LINES = []


def log(message):
    print(message)
    LINES.append(message)


def show(ax, img, title, vmin=None, vmax=None):
    data = img.detach().numpy() if torch.is_tensor(img) else img
    if vmin is None:
        vmin, vmax = float(data.min()), float(data.max())
    ax.imshow(data, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return vmin, vmax


start_time = time.time()
torch.manual_seed(SEED)
log(f"Lab 7.  seed={SEED}, {SIDE}x{SIDE}, p={P}, q={Q}, T={T}")
log("")

# ===========================================================================
# Module 1
# ===========================================================================
log("=" * 72)
log("Task 3a: GMRF prior samples, 200 sweeps from x = 0")
log("=" * 72)

R["seed"] = SEED
R["side"] = SIDE
R["p"], R["q"], R["T"] = P, Q, T
R["task3a"] = {}

gmrf_samples = {}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
torch.manual_seed(SEED)          # one stream, so the three draws are independent
for ax, sx in zip(axes, SIGMA_X_GRID):
    sample = lab7.sample_gmrf((SIDE, SIDE), sx, 200)
    gmrf_samples[sx] = sample
    lo, hi = show(ax, sample, rf"$\sigma_x = {sx}$")
    ax.set_xlabel(f"display range [{lo:.4f}, {hi:.4f}]", fontsize=8)
    spread = float((sample - sample.mean()).std().item())
    R["task3a"][str(sx)] = {"vmin": lo, "vmax": hi, "range": hi - lo,
                            "mean": float(sample.mean().item()),
                            "spread": spread}
    log(f"sigma_x={sx:<5}  display range [{lo:+.4f}, {hi:+.4f}]  "
        f"width {hi - lo:.4f}  mean {float(sample.mean()):+.4f}  "
        f"sd about mean {spread:.4f}")
fig.suptitle("D1: GMRF prior samples, 200 Gibbs sweeps from $x=0$",
             fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d1_gmrf.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ratio of spread to sigma_x, which should be roughly constant
log("")
for sx in SIGMA_X_GRID:
    entry = R["task3a"][str(sx)]
    log(f"  sigma_x={sx:<5} spread/sigma_x = "
        f"{entry['spread'] / sx:.3f}")

# The conditional (2) has a mean that does not involve sigma_x and a standard
# deviation proportional to it, so a chain started at x = 0 and driven by the
# same random numbers produces samples exactly proportional to sigma_x.  Check
# it, since it is the precise answer to "what changed with sigma_x".
torch.manual_seed(SEED)
ref = lab7.sample_gmrf((SIDE, SIDE), 0.05, 200)
torch.manual_seed(SEED)
scaled = lab7.sample_gmrf((SIDE, SIDE), 0.2, 200)
scaling_error = float((scaled - 4.0 * ref).abs().max().item())
R["scaling_check"] = {"max_abs_error": scaling_error,
                      "relative": scaling_error / float(scaled.abs().max())}
log("")
log(f"exact scaling: with the same random numbers, the sigma_x=0.2 sample "
    f"equals 4x the sigma_x=0.05 sample to {scaling_error:.2e} "
    f"({scaling_error / float(scaled.abs().max()):.1e} of its peak)")

log("")
log("=" * 72)
log("Task 3b: brightness drift, 500 sweeps")
log("=" * 72)
torch.manual_seed(SEED)
_, means, spreads = lab7.sample_gmrf((SIDE, SIDE), SIGMA_X, 500,
                                     record_mean=True)
R["task3b"] = {"means": means, "spreads": spreads, "sigma_x": SIGMA_X}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
ax1.plot(range(1, 501), means, lw=1.1)
ax1.axhline(0.0, color="k", lw=0.6, ls=":")
ax1.set_xlabel("sweep")
ax1.set_ylabel(r"mean$(x)$")
ax1.set_title(r"Whole-image mean: wanders", fontsize=10)
ax1.grid(alpha=0.3)
ax2.plot(range(1, 501), spreads, lw=1.1, color="C1")
ax2.set_xlabel("sweep")
ax2.set_ylabel(r"sd$(x - $mean$(x))$")
ax2.set_title("Spread about the mean: converges", fontsize=10)
ax2.grid(alpha=0.3)
fig.suptitle(rf"D2: GMRF prior, $\sigma_x = {SIGMA_X}$, 500 sweeps",
             fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d2_drift.png", dpi=150, bbox_inches="tight")
plt.close(fig)

mean_range = max(means) - min(means)
late_spread = spreads[-100:]
log(f"mean(x):   start {means[0]:+.5f}  end {means[-1]:+.5f}  "
    f"min {min(means):+.5f}  max {max(means):+.5f}  total range {mean_range:.5f}")
log(f"           |mean| at sweep 100/300/500: {abs(means[99]):.5f} / "
    f"{abs(means[299]):.5f} / {abs(means[499]):.5f}")
log(f"spread:    start {spreads[0]:.5f}  end {spreads[-1]:.5f}  "
    f"last-100 mean {np.mean(late_spread):.5f}  "
    f"last-100 sd {np.std(late_spread):.6f}")
R["task3b"].update({
    "mean_range": mean_range,
    "mean_first": means[0], "mean_last": means[-1],
    "mean_min": min(means), "mean_max": max(means),
    "spread_first": spreads[0], "spread_last": spreads[-1],
    "spread_last100_mean": float(np.mean(late_spread)),
    "spread_last100_sd": float(np.std(late_spread)),
})

# A random walk grows like sqrt(sweeps); report the drift's own scale.
first_half = float(np.std(means[:250]))
second_half = float(np.std(means[250:]))
log(f"           sd of mean over sweeps 1-250: {first_half:.5f}, "
    f"251-500: {second_half:.5f}")
R["task3b"]["mean_sd_first_half"] = first_half
R["task3b"]["mean_sd_second_half"] = second_half

# ===========================================================================
# Module 2
# ===========================================================================
log("")
log("=" * 72)
log("Task 6a: Metropolis proposal widths, 300 sweeps each")
log("=" * 72)
R["task6a"] = {}
qggmrf_samples = {}
energy_curves = {}

for sp in SIGMA_PROP_GRID:
    torch.manual_seed(SEED)
    sample, rates, energies = lab7.sample_qggmrf(
        (SIDE, SIDE), SIGMA_X, P, Q, T, sp, 300)
    qggmrf_samples[sp] = sample
    energy_curves[sp] = energies
    final_rate = rates[-1]
    mean_rate = float(np.mean(rates))
    R["task6a"][str(sp)] = {
        "accept_rates": rates, "energies": energies,
        "final_accept": final_rate, "mean_accept": mean_rate,
        "final_energy": energies[-1],
        "energy_drop_last50": energies[-50] - energies[-1],
        "spread": float((sample - sample.mean()).std().item()),
    }
    log(f"sigma_prop={sp:<6} final accept {final_rate:.4f}  "
        f"mean accept {mean_rate:.4f}  final u(x) {energies[-1]:.2f}  "
        f"drop over last 50 sweeps {energies[-50] - energies[-1]:+.2f}  "
        f"sd {float((sample - sample.mean()).std()):.4f}")

# Starting from x = 0 the energy is 0, below any typical sample, so it must
# RISE to the equilibrium level.  "Lowest final energy" therefore picks the
# LEAST converged run.  The right criterion is which run has stopped moving:
# the smallest relative trend in u(x) over the final 100 sweeps.
for sp in SIGMA_PROP_GRID:
    e = np.array(R["task6a"][str(sp)]["energies"])
    slope = float(np.polyfit(np.arange(200, 300), e[200:300], 1)[0])
    R["task6a"][str(sp)]["slope_last100"] = slope
    R["task6a"][str(sp)]["drift_pct_per_100"] = 100.0 * slope * 100.0 / e[-1]
    log(f"sigma_prop={sp:<6} energy trend over the last 100 sweeps "
        f"{slope:+8.2f}/sweep = {100.0 * slope * 100.0 / e[-1]:+6.2f}% per 100")

best_sp = min(SIGMA_PROP_GRID,
              key=lambda s: abs(R["task6a"][str(s)]["drift_pct_per_100"]))
R["best_sigma_prop"] = best_sp
log(f"flattest energy, so the only equilibrated run: sigma_prop = {best_sp}")

# One width beyond the required three, to show the failure the page predicts
# at the large end, which does not appear at 0.2.
torch.manual_seed(SEED)
_, rates_x, energies_x = lab7.sample_qggmrf(
    (SIDE, SIDE), SIGMA_X, P, Q, T, SIGMA_PROP_EXTRA, 300)
R["task6a_extra"] = {"sigma_prop": SIGMA_PROP_EXTRA,
                     "final_accept": rates_x[-1],
                     "mean_accept": float(np.mean(rates_x)),
                     "final_energy": energies_x[-1],
                     "energies": energies_x}
log(f"[beyond the required three] sigma_prop={SIGMA_PROP_EXTRA}: "
    f"accept {rates_x[-1]:.4f}, final u(x) {energies_x[-1]:.2f}")

fig, axes = plt.subplots(1, 3, figsize=(11, 4.1))
for ax, sp in zip(axes, SIGMA_PROP_GRID):
    lo, hi = show(ax, qggmrf_samples[sp], rf"$\sigma_{{prop}} = {sp}$")
    ax.set_xlabel(f"accept rate {R['task6a'][str(sp)]['final_accept']:.3f}\n"
                  f"range [{lo:.4f}, {hi:.4f}]", fontsize=8)
fig.suptitle("D3: QGGMRF prior samples, 300 Metropolis sweeps from $x=0$",
             fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d3_qggmrf.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.3))
for sp in SIGMA_PROP_GRID:
    ax.plot(range(1, 301), energy_curves[sp], lw=1.2,
            label=rf"$\sigma_{{prop}}={sp}$ "
                  rf"(accept {R['task6a'][str(sp)]['final_accept']:.3f})")
ax.plot(range(1, 301), energies_x, lw=1.0, ls="--", color="0.45",
        label=rf"$\sigma_{{prop}}={SIGMA_PROP_EXTRA}$ "
              rf"(accept {rates_x[-1]:.3f}, beyond the three)")
ax.set_xlabel("sweep")
ax.set_ylabel(r"energy $u(x)$")
ax.set_yscale("log")
ax.set_title(rf"D4: QGGMRF energy against sweep, $\sigma_x={SIGMA_X}$",
             fontsize=11)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d4_energy.png", dpi=150, bbox_inches="tight")
plt.close(fig)

log("")
log("=" * 72)
log(f"Task 6b: best sigma_prop = {best_sp}, beside the GMRF sample")
log("=" * 72)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 4.4))
lo1, hi1 = show(ax1, gmrf_samples[SIGMA_X],
                rf"GMRF (Gibbs), $\sigma_x={SIGMA_X}$")
ax1.set_xlabel(f"range [{lo1:.4f}, {hi1:.4f}]", fontsize=8)
lo2, hi2 = show(ax2, qggmrf_samples[best_sp],
                rf"QGGMRF (Metropolis), $\sigma_x={SIGMA_X}$")
ax2.set_xlabel(f"range [{lo2:.4f}, {hi2:.4f}]", fontsize=8)
fig.suptitle("D5: the two priors, sampled", fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d5_compare.png", dpi=150, bbox_inches="tight")
plt.close(fig)


def jump_stats(img):
    """Return scale-free statistics of the neighbouring-pixel differences.

    Kurtosis is the standard measure of how heavy the tails are: a Gaussian
    scores 3, and natural images score far higher because they are mostly
    flat with occasional edges.
    """
    horizontal = (img[:, 1:] - img[:, :-1]).reshape(-1)
    vertical = (img[1:, :] - img[:-1, :]).reshape(-1)
    signed = torch.cat([horizontal, vertical])
    both = signed.abs()
    centred = signed - signed.mean()
    kurtosis = float((centred ** 4).mean().item()
                     / (centred ** 2).mean().item() ** 2)
    return (float(both.std().item()),
            float(torch.quantile(both, 0.999).item()),
            float(both.max().item()),
            kurtosis)


gm_sd, gm_p999, gm_max, gm_kurt = jump_stats(gmrf_samples[SIGMA_X])
qg_sd, qg_p999, qg_max, qg_kurt = jump_stats(qggmrf_samples[best_sp])
R["task6b"] = {"sigma_prop": best_sp,
               "gmrf_jump_sd": gm_sd, "gmrf_jump_p999": gm_p999,
               "gmrf_jump_max": gm_max, "gmrf_kurtosis": gm_kurt,
               "qggmrf_jump_sd": qg_sd, "qggmrf_jump_p999": qg_p999,
               "qggmrf_jump_max": qg_max, "qggmrf_kurtosis": qg_kurt,
               "gmrf_range": hi1 - lo1, "qggmrf_range": hi2 - lo2}
log(f"neighbour differences, GMRF:   sd {gm_sd:.4f}  "
    f"99.9th pct {gm_p999:.4f}  max {gm_max:.4f}")
log(f"neighbour differences, QGGMRF: sd {qg_sd:.4f}  "
    f"99.9th pct {qg_p999:.4f}  max {qg_max:.4f}")
log(f"ratio of 99.9th percentile to sd, GMRF {gm_p999 / gm_sd:.3f}, "
    f"QGGMRF {qg_p999 / qg_sd:.3f}")
log(f"kurtosis of neighbour differences, GMRF {gm_kurt:.3f}, "
    f"QGGMRF {qg_kurt:.3f}  (a Gaussian scores 3)")
R["task6b"]["gmrf_tail_ratio"] = gm_p999 / gm_sd
R["task6b"]["qggmrf_tail_ratio"] = qg_p999 / qg_sd

# ===========================================================================
# Module 3
# ===========================================================================
log("")
log("=" * 72)
log("Task 7a: posterior sampling on a kodim23 crop")
log("=" * 72)

full = lab3.load_pgm("data/kodim23.pgm")
log(f"kodim23 loaded: {tuple(full.shape)}, range "
    f"[{float(full.min()):.4f}, {float(full.max()):.4f}]")

# Content-rich crop: the 256x256 window with the largest mean absolute
# gradient, searched on a stride of 32.
height, width = full.shape
best = None
for i in range(0, height - SIDE + 1, 32):
    for j in range(0, width - SIDE + 1, 32):
        window = full[i:i + SIDE, j:j + SIDE]
        energy = float((window[:, 1:] - window[:, :-1]).abs().mean()
                       + (window[1:, :] - window[:-1, :]).abs().mean())
        if best is None or energy > best[0]:
            best = (energy, i, j)
_, crop_i, crop_j = best
clean = full[crop_i:crop_i + SIDE, crop_j:crop_j + SIDE].clone()
R["crop"] = [crop_i, crop_j, SIDE]
R["crop_gradient"] = best[0]
log(f"crop: rows {crop_i}:{crop_i + SIDE}, cols {crop_j}:{crop_j + SIDE}  "
    f"(mean |gradient| {best[0]:.5f}, the largest of the windows searched)")

torch.manual_seed(SEED)
noise = SIGMA_W * torch.randn(clean.shape, dtype=torch.float64)
y = clean + noise
log(f"noisy y: RMSE against clean {lab7.rmse(y, clean):.6f} "
    f"(sigma_w = {SIGMA_W})")

ph_sd, ph_p999, ph_max, ph_kurt = jump_stats(clean)
R["photo_jump"] = {"sd": ph_sd, "p999": ph_p999, "max": ph_max,
                   "kurtosis": ph_kurt, "tail_ratio": ph_p999 / ph_sd}
log(f"the real photograph, same statistics: neighbour-difference sd "
    f"{ph_sd:.4f}, 99.9th pct {ph_p999:.4f}, max {ph_max:.4f}, "
    f"tail ratio {ph_p999 / ph_sd:.3f}, kurtosis {ph_kurt:.2f}")
log(f"  -> GMRF kurtosis {R['task6b']['gmrf_kurtosis']:.2f}, QGGMRF "
    f"{R['task6b']['qggmrf_kurtosis']:.2f}, photograph {ph_kurt:.2f}")

torch.manual_seed(SEED + 1)
post_mean, post_std, energy_hist = lab7.posterior_statistics(
    y, SIGMA_W, SIGMA_X, 100, 400)

torch.manual_seed(SEED + 2)
single = y.clone()
for _ in range(100 + 1):
    single = lab7.gibbs_sweep_posterior(single, y, SIGMA_W, SIGMA_X)

identity_kernel = torch.ones(1, 1, dtype=torch.float64)
map_estimate, map_cost = lab3.gradient_descent(
    y, identity_kernel, SIGMA_W, SIGMA_X, MAP_ITERS)
map_converged = map_cost[-2] - map_cost[-1]
log(f"MAP: {MAP_ITERS} gradient-descent iterations, final cost "
    f"{map_cost[-1]:.6f}, last-step decrease {map_converged:.3e}")

rmse_y = lab7.rmse(y, clean)
rmse_single = lab7.rmse(single, clean)
rmse_mean = lab7.rmse(post_mean, clean)
rmse_map = lab7.rmse(map_estimate, clean)
mean_vs_map = float((post_mean - map_estimate).abs().max().item())
mean_vs_map_rms = float(((post_mean - map_estimate) ** 2).mean().sqrt().item())

R["task7a"] = {
    "rmse_noisy": rmse_y, "rmse_single": rmse_single,
    "rmse_mean": rmse_mean, "rmse_map": rmse_map,
    "map_iters": MAP_ITERS, "map_final_cost": map_cost[-1],
    "map_last_decrease": map_converged,
    "mean_vs_map_max": mean_vs_map, "mean_vs_map_rms": mean_vs_map_rms,
    "energy_history": energy_hist,
    "std_min": float(post_std.min().item()),
    "std_max": float(post_std.max().item()),
    "std_mean": float(post_std.mean().item()),
}
log(f"RMSE vs clean:  noisy y {rmse_y:.6f}   single sample {rmse_single:.6f}"
    f"   posterior mean {rmse_mean:.6f}   MAP {rmse_map:.6f}")
log(f"posterior mean vs MAP:  max |difference| {mean_vs_map:.6f}, "
    f"RMS {mean_vs_map_rms:.6f}")

fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
show(axes[0], clean, "clean crop", 0.0, 1.0)
show(axes[1], y, f"noisy $y$\nRMSE {rmse_y:.4f}", 0.0, 1.0)
show(axes[2], single, f"one posterior sample\nRMSE {rmse_single:.4f}",
     0.0, 1.0)
show(axes[3], post_mean, f"posterior mean\nRMSE {rmse_mean:.4f}", 0.0, 1.0)
show(axes[4], map_estimate, f"MAP estimate\nRMSE {rmse_map:.4f}", 0.0, 1.0)
fig.suptitle(rf"D6: denoising, $\sigma_w={SIGMA_W}$, $\sigma_x={SIGMA_X}$, "
             rf"all displayed over $[0,1]$", fontsize=11, y=1.06)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d6_denoise.png", dpi=150, bbox_inches="tight")
plt.close(fig)

lo, hi = float(post_std.min()), float(post_std.max())
fig, ax1 = plt.subplots(figsize=(5.6, 4.6))
im = ax1.imshow(post_std.numpy(), cmap="gray", vmin=lo, vmax=hi)
ax1.set_title(f"D7: pixelwise standard deviation, 400 kept sweeps\n"
              f"display range [{lo:.5f}, {hi:.5f}]", fontsize=10)
ax1.set_xticks([]); ax1.set_yticks([])
fig.colorbar(im, ax=ax1, fraction=0.046)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d7_std.png", dpi=150, bbox_inches="tight")
plt.close(fig)

log(f"pixelwise sd: min {lo:.5f}  max {hi:.5f}  mean "
    f"{float(post_std.mean()):.5f}")

# The posterior precision is I/sigma_w^2 + B, which does not involve y at all,
# so the posterior covariance carries no information about the image and the
# uncertainty map is flat except at the boundary.  Compute the exact marginal
# sd on smaller lattices, where the inverse is affordable, and confirm that
# the interior value does not depend on the lattice size.
# Correlate the uncertainty with local gradient magnitude, to back up D7.
grad_mag = torch.zeros_like(clean)
grad_mag[:, :-1] += (clean[:, 1:] - clean[:, :-1]).abs()
grad_mag[:-1, :] += (clean[1:, :] - clean[:-1, :]).abs()

exact_by_size = {}
for small_side in (32, 48):
    dim = small_side * small_side
    prior_hessian = torch.zeros(dim, dim, dtype=torch.float64)
    for k in range(dim):
        basis = torch.zeros(dim, dtype=torch.float64)
        basis[k] = 1.0
        prior_hessian[:, k] = lab3.prior_grad(
            basis.view(small_side, small_side), SIGMA_X).reshape(-1)
    precision_matrix = torch.eye(dim, dtype=torch.float64) / SIGMA_W ** 2 \
        + prior_hessian
    sd_exact = torch.linalg.inv(precision_matrix).diagonal().sqrt() \
        .view(small_side, small_side)
    core = sd_exact[6:-6, 6:-6]
    exact_by_size[small_side] = {
        "interior": float(core.mean().item()),
        "interior_spread": float((core.max() - core.min()).item()),
        "corner": float(sd_exact[0, 0].item()),
        "edge_mid": float(sd_exact[0, small_side // 2].item()),
    }
    log(f"exact marginal sd on {small_side}x{small_side}: interior "
        f"{float(core.mean()):.6f} (constant to "
        f"{float(core.max() - core.min()):.1e}), corner "
        f"{float(sd_exact[0, 0]):.6f}, edge midpoint "
        f"{float(sd_exact[0, small_side // 2]):.6f}")
R["exact_sd"] = exact_by_size
exact_interior = exact_by_size[48]["interior"]
log(f"interior value is the same on both lattices to "
    f"{abs(exact_by_size[32]['interior'] - exact_by_size[48]['interior']):.2e}, "
    f"so it is the 256x256 interior value too")
log(f"sampled mean sd {float(post_std.mean()):.5f} vs exact interior "
    f"{exact_interior:.5f}: {100 * (float(post_std.mean()) / exact_interior - 1):+.2f}%")
R["task7a"]["exact_interior_sd"] = exact_interior
R["task7a"]["sampled_vs_exact_pct"] = \
    100 * (float(post_std.mean()) / exact_interior - 1)
R["task7a"]["corner_excess_pct"] = \
    100 * (exact_by_size[48]["corner"] / exact_interior - 1)

# The 400 kept sweeps leave enough Monte Carlo noise to bury the boundary
# structure, so run a longer chain to show what the map actually looks like.
torch.manual_seed(SEED + 5)
_, post_std_long, _ = lab7.posterior_statistics(
    y, SIGMA_W, SIGMA_X, 100, KEEP_LONG)
R["task7a"]["std_long_min"] = float(post_std_long.min().item())
R["task7a"]["std_long_max"] = float(post_std_long.max().item())
R["task7a"]["std_long_mean"] = float(post_std_long.mean().item())
long_corr = float(np.corrcoef(grad_mag.reshape(-1).numpy(),
                              post_std_long.reshape(-1).numpy())[0, 1])
R["task7a"]["std_long_grad_corr"] = long_corr
log(f"long run ({KEEP_LONG} kept sweeps): sd min "
    f"{float(post_std_long.min()):.5f} max {float(post_std_long.max()):.5f} "
    f"mean {float(post_std_long.mean()):.5f}, correlation with |gradient| "
    f"{long_corr:+.4f}")

# Three panels that make the structure visible: the exact field on a small
# lattice where the boundary ring is resolvable, the long sampled run, and a
# row-averaged profile in which averaging 256 columns beats the noise down.
dim = 48 * 48
prior_hessian = torch.zeros(dim, dim, dtype=torch.float64)
for k in range(dim):
    basis = torch.zeros(dim, dtype=torch.float64)
    basis[k] = 1.0
    prior_hessian[:, k] = lab3.prior_grad(basis.view(48, 48),
                                          SIGMA_X).reshape(-1)
sd_exact_field = torch.linalg.inv(
    torch.eye(dim, dtype=torch.float64) / SIGMA_W ** 2
    + prior_hessian).diagonal().sqrt().view(48, 48)

fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(14.2, 4.3))
im = axa.imshow(sd_exact_field.numpy(), cmap="gray")
axa.set_title("exact marginal sd, 48x48 lattice\n(no sampling at all)",
              fontsize=9)
axa.set_xticks([]); axa.set_yticks([])
fig.colorbar(im, ax=axa, fraction=0.046)

im = axb.imshow(post_std_long.numpy(), cmap="gray")
axb.set_title(f"sampled, {KEEP_LONG} kept sweeps\nrange "
              f"[{float(post_std_long.min()):.5f}, "
              f"{float(post_std_long.max()):.5f}]", fontsize=9)
axb.set_xticks([]); axb.set_yticks([])
fig.colorbar(im, ax=axb, fraction=0.046)

profile_long = post_std_long.mean(dim=1).numpy()
profile_short = post_std.mean(dim=1).numpy()
axc.plot(profile_short, lw=0.9, color="0.65", label="400 kept sweeps")
axc.plot(profile_long, lw=1.3, color="C0", label=f"{KEEP_LONG} kept sweeps")
axc.axhline(exact_interior, color="C3", ls="--", lw=1.1,
            label=f"exact interior {exact_interior:.5f}")
axc.set_xlabel("row")
axc.set_ylabel("sd, averaged across the 256 columns")
axc.set_title("row-averaged profile\n(averaging beats the Monte Carlo noise "
              "down)", fontsize=9)
axc.grid(alpha=0.3)
axc.legend(fontsize=7)
fig.suptitle("D7 supplement: the uncertainty is flat in the interior and "
             "rises only at the boundary", fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d7_long.png", dpi=150, bbox_inches="tight")
plt.close(fig)

edge_rise = 100 * (profile_long[0] / float(np.median(profile_long[20:-20])) - 1)
R["task7a"]["profile_edge_rise_pct"] = float(edge_rise)
R["task7a"]["profile_interior_median"] = float(np.median(profile_long[20:-20]))
log(f"row-averaged profile: interior median "
    f"{float(np.median(profile_long[20:-20])):.5f}, first row "
    f"{profile_long[0]:.5f} ({edge_rise:+.1f}%)")

# The single sample's RMSE should be the mean's RMSE and the posterior sd
# added in quadrature; check that it is.
predicted = float(np.sqrt(rmse_mean ** 2 + exact_interior ** 2))
R["task7a"]["single_rmse_predicted"] = predicted
log(f"single-sample RMSE: measured {rmse_single:.6f}, predicted from "
    f"sqrt(mean RMSE^2 + posterior sd^2) = {predicted:.6f} "
    f"({100 * (rmse_single / predicted - 1):+.2f}%)")

flat = grad_mag.reshape(-1)
sd_flat = post_std.reshape(-1)
corr = float(np.corrcoef(flat.numpy(), sd_flat.numpy())[0, 1])
smooth_q = torch.quantile(flat, 0.25)
edge_q = torch.quantile(flat, 0.95)
sd_smooth = float(sd_flat[flat <= smooth_q].mean().item())
sd_edge = float(sd_flat[flat >= edge_q].mean().item())
R["task7a"].update({"std_grad_corr": corr, "std_flat_quartile": sd_smooth,
                    "std_edge_top5pct": sd_edge})
log(f"correlation between pixelwise sd and local |gradient|: {corr:+.4f}")
log(f"mean sd in the flattest quarter {sd_smooth:.5f}, "
    f"in the top 5% of edges {sd_edge:.5f}  "
    f"(ratio {sd_edge / sd_smooth:.3f})")

log("")
log("=" * 72)
log("Task 8a: burn-in, two starting points, 500 sweeps each")
log("=" * 72)
torch.manual_seed(SEED + 3)
x_from_y = y.clone()
energy_from_y = []
for _ in range(500):
    x_from_y = lab7.gibbs_sweep_posterior(x_from_y, y, SIGMA_W, SIGMA_X)
    energy_from_y.append(float(lab7.posterior_energy(
        x_from_y, y, SIGMA_W, SIGMA_X).item()))

torch.manual_seed(SEED + 4)
x_from_zero = torch.zeros_like(y)
energy_from_zero = []
for _ in range(500):
    x_from_zero = lab7.gibbs_sweep_posterior(x_from_zero, y, SIGMA_W, SIGMA_X)
    energy_from_zero.append(float(lab7.posterior_energy(
        x_from_zero, y, SIGMA_W, SIGMA_X).item()))

R["task8a"] = {"from_y": energy_from_y, "from_zero": energy_from_zero}

# When do the two become indistinguishable?  Two independent chains at
# equilibrium still differ by their own sweep-to-sweep fluctuation, so the raw
# gap never reaches zero and a fixed band is tripped by ordinary excursions.
# The clean statistic is how long each chain takes to reach the equilibrium
# level, measured as a fraction of that level.
equilibrium = float(np.mean(energy_from_y[-200:]))
tail_sd = float(np.std(energy_from_y[-200:]))


def first_within(curve, tolerance):
    """First sweep (1-based) at which the curve is within tolerance of the
    equilibrium level and stays within it for every later sweep."""
    outside = [k for k, v in enumerate(curve)
               if abs(v - equilibrium) / equilibrium >= tolerance]
    return (outside[-1] + 2) if outside else 1


reach = {}
for tol in (0.10, 0.05, 0.02, 0.01):
    reach[str(tol)] = {"from_y": first_within(energy_from_y, tol),
                       "from_zero": first_within(energy_from_zero, tol)}
    log(f"within {100 * tol:4.0f}% of equilibrium and staying there: "
        f"from y at sweep {reach[str(tol)]['from_y']}, "
        f"from 0 at sweep {reach[str(tol)]['from_zero']}")

burn_in_needed = reach["0.01"]["from_zero"]
R["task8a"].update({
    "equilibrium": equilibrium, "tail_sd": tail_sd,
    "tail_sd_pct": 100.0 * tail_sd / equilibrium,
    "reach": reach, "burn_in_needed": burn_in_needed,
    "energy_from_y_1": energy_from_y[0],
    "energy_from_zero_1": energy_from_zero[0],
    "zero_start_excess": energy_from_zero[0] / equilibrium,
    "from_zero_sweep2_pct": 100 * (energy_from_zero[1] - equilibrium) / equilibrium,
    "from_zero_sweep3_pct": 100 * (energy_from_zero[2] - equilibrium) / equilibrium,
    "from_zero_sweep5_pct": 100 * (energy_from_zero[4] - equilibrium) / equilibrium,
    "burn_in_used": 100,
    "burn_in_margin": 100.0 / burn_in_needed,
})
log(f"equilibrium energy {equilibrium:.1f}, sweep-to-sweep sd {tail_sd:.1f} "
    f"({100 * tail_sd / equilibrium:.2f}% of the level)")
log(f"start from y: energy at sweep 1 is {energy_from_y[0]:.1f}, already at "
    f"equilibrium")
log(f"start from 0: energy at sweep 1 is {energy_from_zero[0]:.1f}, "
    f"{energy_from_zero[0] / equilibrium:.1f} times the equilibrium level; "
    f"sweep 2 {100 * (energy_from_zero[1] - equilibrium) / equilibrium:+.1f}%, "
    f"sweep 3 {100 * (energy_from_zero[2] - equilibrium) / equilibrium:+.2f}%, "
    f"sweep 5 {100 * (energy_from_zero[4] - equilibrium) / equilibrium:+.2f}%")
log(f"=> burn-in actually needed: about {burn_in_needed} sweeps; Task 7a used "
    f"100, a margin of {100.0 / burn_in_needed:.0f}x")

# The transient from x = 0 is twelve times the equilibrium level and over in
# three sweeps, so one pair of axes cannot show both it and the agreement that
# follows.  Two panels: the transient, then the settled region.
fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.4, 4.3))

axl.semilogy(range(1, 31), energy_from_y[:30], lw=1.3, marker="o", ms=3,
             label=r"start $x = y$")
axl.semilogy(range(1, 31), energy_from_zero[:30], lw=1.3, marker="s", ms=3,
             label=r"start $x = 0$")
axl.axhline(equilibrium, color="k", ls=":", lw=0.9,
            label=f"equilibrium {equilibrium:.0f}")
axl.set_xlabel("sweep")
axl.set_ylabel(r"posterior energy $u(x)$")
axl.set_title("the first 30 sweeps, log scale", fontsize=10)
axl.grid(alpha=0.3)
axl.legend(fontsize=8)

axr.plot(range(1, 501), energy_from_y, lw=0.9, label=r"start $x = y$")
axr.plot(range(1, 501), energy_from_zero, lw=0.9, label=r"start $x = 0$")
axr.axhline(equilibrium, color="k", ls=":", lw=0.9)
axr.axvline(100, color="0.4", ls="--", lw=1.0,
            label="burn-in used in Task 7a")
axr.axvline(burn_in_needed, color="C3", ls="-", lw=1.2,
            label=f"burn-in actually needed ({burn_in_needed})")
axr.set_ylim(equilibrium - 6 * tail_sd, equilibrium + 6 * tail_sd)
axr.set_xlabel("sweep")
axr.set_ylabel(r"posterior energy $u(x)$")
axr.set_title("all 500 sweeps, linear scale about the equilibrium level",
              fontsize=10)
axr.grid(alpha=0.3)
axr.legend(fontsize=8)

fig.suptitle("D8: two starting points for the posterior sampler", fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d8_burnin.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ===========================================================================
log("")
log(f"total time {time.time() - start_time:.1f}s")
with open("results.json", "w") as handle:
    json.dump(R, handle, indent=1)
with open("results.txt", "w") as handle:
    handle.write("\n".join(LINES) + "\n")
log("wrote results.json, results.txt and figures/")
