"""ECE 60141 Lab 4: experiment driver.

Imports lab4.py, runs every check and experiment required by the handout, and
writes the figures into figures/ and the numbers into results.txt and
results.json.

Part A (shape plots) and Part B (checks) need no image data and run on their
own.  Part C (the six reconstructions) needs data/kodim23.pgm and
data/levin09_kernel1.txt and is skipped with a message if they are absent.

Usage:  python run_lab4.py
"""

import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import lab4
from lab4 import (NEIGHBORS, analytic_gradient, load_kernel, load_pgm,
                  neighbor_diffs, optimal_step_size, reconstruct, rho,
                  rho_prime, rho_quadratic, rho_quadratic_prime, reconstruct,
                  surrogate_weights, true_cost, true_gradient)
import lab3

# ---------------------------------------------------------------------------
# Configuration -- every number here comes from the handout's parameter table
# ---------------------------------------------------------------------------

SEED = 0
DATA = os.environ.get("LAB4_DATA", "data")
FIGS = os.environ.get("LAB4_FIGS", "figures")
P, Q = 2.0, 1.2                 # fixed for the whole lab
SIGMA_W = 0.02                  # noise std, and the level the cost assumes
NUM_ITERS = int(os.environ.get("LAB4_ITERS", "50"))
OMEGA = 1.0
SIGMA_X_PLOT, T_PLOT = 0.2, 1.0  # shape plots only (D1, D3)
CROP = 128

#         tag   prior            T       sigma_x  label
RUNS = [("R1", "Gaussian MRF", 100.0, 0.036, "center"),
        ("R2", "QGGMRF",         1.0, 0.020, "center"),
        ("R3", "QGGMRF",         1.0, 0.010, "center / 2"),
        ("R4", "QGGMRF",         1.0, 0.040, r"center $\times$ 2"),
        ("R5", "Gaussian MRF", 100.0, 0.018, "center / 2"),
        ("R6", "Gaussian MRF", 100.0, 0.072, r"center $\times$ 2")]

os.makedirs(FIGS, exist_ok=True)
R, log_lines = {}, []


def log(line=""):
    print(line)
    log_lines.append(str(line))


def rmse(x_hat, x):
    return torch.sqrt(((x_hat - x) ** 2).mean()).item()


def show(ax, img, title, vmin=0.0, vmax=1.0):
    ax.imshow(img.detach().numpy(), cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


# ===========================================================================
# Part A: the shape plots, D1 and D3.  No image data needed.
# ===========================================================================

log("=" * 72)
log("Part A: potential and surrogate shape plots")
log("=" * 72)

delta = torch.linspace(-0.3, 0.3, 2001, dtype=torch.float64)
sx, T1 = SIGMA_X_PLOT, T_PLOT

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
axes[0].plot(delta, rho_quadratic(delta, sx), lw=1.8,
             label=r"quadratic, eq. (2)")
axes[0].plot(delta, rho(delta, sx, P, Q, T1), lw=1.8, ls="--", color="crimson",
             label=r"QGGMRF, eq. (3)")
axes[0].set_xlabel(r"$\Delta$")
axes[0].set_ylabel(r"$\rho(\Delta)$")
axes[0].set_title("(a) potential", fontsize=10)

axes[1].plot(delta, rho_quadratic_prime(delta, sx), lw=1.8,
             label=r"quadratic, eq. (2)")
axes[1].plot(delta, rho_prime(delta, sx, P, Q, T1), lw=1.8, ls="--",
             color="crimson", label=r"QGGMRF, eq. (4)")
axes[1].set_xlabel(r"$\Delta$")
axes[1].set_ylabel(r"$\rho'(\Delta)$")
axes[1].set_title("(b) influence function", fontsize=10)

for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.axvline(0, color="k", lw=0.6, alpha=0.4)
fig.suptitle(rf"$p={P}$, $q={Q}$, $T={T1}$, $\sigma_x={sx}$", fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d1_potential_influence.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)

# influence at the largest difference plotted, used in the D1 sentences
edge = torch.tensor(0.3, dtype=torch.float64)
R["influence_quad_at_0.3"] = rho_quadratic_prime(edge, sx).item()
R["influence_qggmrf_at_0.3"] = rho_prime(edge, sx, P, Q, T1).item()
R["influence_ratio_at_0.3"] = (R["influence_quad_at_0.3"]
                               / R["influence_qggmrf_at_0.3"])
log(f"influence at Delta=0.3: quadratic {R['influence_quad_at_0.3']:.4f}, "
    f"QGGMRF {R['influence_qggmrf_at_0.3']:.4f}, "
    f"ratio {R['influence_ratio_at_0.3']:.2f}")
R["influence_qggmrf_max"] = rho_prime(
    torch.linspace(0, 5, 200001, dtype=torch.float64), sx, P, Q, T1).max().item()
log(f"QGGMRF influence peaks at {R['influence_qggmrf_max']:.4f} "
    f"and decreases thereafter")

# --- D3: the potential with two touching surrogates ------------------------

def surrogate_curve(d, d_prime, sigma_x, p, q, T):
    """The shifted surrogate of Step 4, which touches rho at +/- d_prime."""
    dp = torch.tensor(d_prime, dtype=torch.float64)
    a2 = rho_prime(dp, sigma_x, p, q, T) / dp
    return a2 / 2.0 * (d ** 2 - dp ** 2) + rho(dp, sigma_x, p, q, T)


fig, ax = plt.subplots(figsize=(7, 4.6))
ax.plot(delta, rho(delta, sx, P, Q, T1), lw=2.2, color="k",
        label=r"QGGMRF $\rho(\Delta)$, eq. (3)")
for d_prime, colour in ((0.02, "tab:blue"), (0.15, "crimson")):
    curve = surrogate_curve(delta, d_prime, sx, P, Q, T1)
    ax.plot(delta, curve, lw=1.6, ls="--", color=colour,
            label=rf"surrogate at $\Delta' = {d_prime}$")
    pts = torch.tensor([-d_prime, d_prime], dtype=torch.float64)
    ax.plot(pts, rho(pts, sx, P, Q, T1), "o", color=colour, ms=7,
            markerfacecolor="white", markeredgewidth=1.8)
ax.set_xlabel(r"$\Delta$")
ax.set_ylabel(r"$\rho(\Delta)$")
ax.set_ylim(0, float(rho(delta, sx, P, Q, T1).max()) * 2.4)
ax.grid(alpha=0.3)
ax.legend(fontsize=8.5)
ax.set_title(rf"Touching surrogates, $p={P}$, $q={Q}$, $T={T1}$, "
             rf"$\sigma_x={sx}$", fontsize=10)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d3_surrogates.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# quantify the two surrogate properties for the D3 sentence
wide = torch.linspace(-0.6, 0.6, 24001, dtype=torch.float64)
gaps, touches = [], []
for d_prime in (0.02, 0.15):
    curve = surrogate_curve(wide, d_prime, sx, P, Q, T1)
    gaps.append((rho(wide, sx, P, Q, T1) - curve).max().item())
    pts = torch.tensor([-d_prime, d_prime], dtype=torch.float64)
    touches.append((surrogate_curve(pts, d_prime, sx, P, Q, T1)
                    - rho(pts, sx, P, Q, T1)).abs().max().item())
R["surrogate_max_violation"] = max(gaps)
R["surrogate_touch_error"] = max(touches)
log(f"surrogate upper bound: max(rho - surrogate) = "
    f"{R['surrogate_max_violation']:.3e} (must be <= 0)")
log(f"surrogate touching error at +/- Delta' = "
    f"{R['surrogate_touch_error']:.3e}")


# ===========================================================================
# Part B: correctness checks that need no image data
# ===========================================================================

log("")
log("=" * 72)
log("Part B: checks")
log("=" * 72)

d_pos = torch.linspace(1e-3, 0.4, 4001, dtype=torch.float64)


def rho_literal(d, s, p, q, T):
    u = (d.abs() / (T * s)) ** (q - p)
    return d.abs() ** p / (p * s ** p) * (u / (1 + u))


def rho_prime_literal(d, s, p, q, T):
    u = (d.abs() / (T * s)) ** (q - p)
    return d.abs() ** (p - 1) / s ** p * (u * (q / p + u) / (1 + u) ** 2) \
        * torch.sign(d)


R["chk_rho_vs_literal"] = ((rho(d_pos, sx, P, Q, T1)
                            - rho_literal(d_pos, sx, P, Q, T1)).abs().max()
                           / rho(d_pos, sx, P, Q, T1).max()).item()
R["chk_rhop_vs_literal"] = ((rho_prime(d_pos, sx, P, Q, T1)
                             - rho_prime_literal(d_pos, sx, P, Q, T1)).abs().max()
                            / rho_prime(d_pos, sx, P, Q, T1).max()).item()

h = 1e-6
d_fd = d_pos[d_pos > 1e-2]
fd = (rho(d_fd + h, sx, P, Q, T1) - rho(d_fd - h, sx, P, Q, T1)) / (2 * h)
R["chk_rhop_vs_fd"] = ((fd - rho_prime(d_fd, sx, P, Q, T1)).abs()
                       / rho_prime(d_fd, sx, P, Q, T1)).max().item()

# equation (15): the Delta' -> 0 limit of equation (14)
zero = torch.zeros(1, dtype=torch.float64)
v0 = lab4._v_factor(zero, sx, P, Q, T1)
R["chk_eq15"] = abs(float((1 + (Q / P) * v0) / (1 + v0) ** 2
                          / (2 * sx ** P)) - 1.0 / (2 * sx ** 2)) * 2 * sx ** 2

# the handout's "common mistake": p = q = 2 gives HALF the quadratic
R["chk_pq2_is_half"] = ((rho(d_pos, sx, 2.0, 2.0, T1)
                         - 0.5 * rho_quadratic(d_pos, sx)).abs().max()
                        / rho_quadratic(d_pos, sx).max()).item()

log(f"stable rho vs literal eq (3)          {R['chk_rho_vs_literal']:.3e}")
log(f"stable rho' vs literal eq (4)         {R['chk_rhop_vs_literal']:.3e}")
log(f"rho' vs finite difference of rho      {R['chk_rhop_vs_fd']:.3e}")
log(f"eq (15) limit exact at Delta' = 0     {R['chk_eq15']:.3e}")
log(f"rho(p=q=2) = half the quadratic       {R['chk_pq2_is_half']:.3e}")

# how far T = 100 actually is from an exact quadratic
R["t100_deviation"] = {}
for s_val in (0.018, 0.036, 0.072):
    dr = torch.linspace(1e-4, 0.3, 4000, dtype=torch.float64)
    dev = ((rho(dr, s_val, P, Q, 100.0) - rho_quadratic(dr, s_val)).abs()
           / rho_quadratic(dr, s_val)).max().item()
    R["t100_deviation"][str(s_val)] = dev
    log(f"T=100, sigma_x={s_val}: max relative deviation from the exact "
        f"quadratic over |Delta|<=0.3 is {dev:.4f}")


# ===========================================================================
# Part C: the six reconstructions.  Needs the image and the kernel.
# ===========================================================================

image_path = f"{DATA}/kodim23.pgm"
kernel_path = f"{DATA}/levin09_kernel1.txt"
have_data = os.path.exists(image_path) and os.path.exists(kernel_path)

if not have_data:
    log("")
    log(f"data not found ({image_path}, {kernel_path}); Part C skipped")
else:
    log("")
    log("=" * 72)
    log("Part C: reconstructions R1 to R6")
    log("=" * 72)

    x_true = load_pgm(image_path)
    a = load_kernel(kernel_path)
    H, W = x_true.shape
    R["seed"], R["H"], R["W"] = SEED, H, W

    torch.manual_seed(SEED)
    y = lab3.forward(x_true, a) + SIGMA_W * torch.randn(H, W,
                                                        dtype=torch.float64)
    R["rmse_y"] = rmse(y, x_true)
    log(f"image {H}x{W}, kernel {tuple(a.shape)} sum {a.sum():.10f}, "
        f"seed {SEED}")
    log(f"RMSE of y against x_true: {R['rmse_y']:.6f}")

    # --- how non-quadratic T = 100 really is on this image's differences ---
    diffs_true, valid_true = neighbor_diffs(x_true)
    present = diffs_true[valid_true].abs()
    R["diff_quantiles"] = {str(p_): float(torch.quantile(present, p_))
                           for p_ in (0.5, 0.9, 0.99, 0.999)}
    R["diff_max"] = float(present.max())
    log("neighbor-difference magnitudes in x_true: "
        + ", ".join(f"{k} quantile {v:.4f}"
                    for k, v in R["diff_quantiles"].items())
        + f", max {R['diff_max']:.4f}")
    for s_val in (0.018, 0.036, 0.072):
        num = rho(present, s_val, P, Q, 100.0)
        den = rho_quadratic(present, s_val)
        weighted = 1.0 - float(num.sum() / den.sum())
        log(f"  T=100, sigma_x={s_val}: the prior total is {weighted*100:.2f}% "
            f"below an exact quadratic on these differences")
        R[f"t100_total_gap_{s_val}"] = weighted

    # --- choose the 128x128 crop ------------------------------------------
    # Score each candidate window by how strong its strongest horizontal step
    # is (we need one for the D7 edge profile) together with its overall
    # contrast, so we do not pick a flat window containing a single spike.
    step = 32
    best = None
    hdiff = (x_true[:, 1:] - x_true[:, :-1]).abs()
    for i in range(0, H - CROP + 1, step):
        for j in range(0, W - CROP + 1, step):
            win = x_true[i:i + CROP, j:j + CROP]
            hwin = hdiff[i:i + CROP, j:j + CROP - 1]
            score = float(torch.quantile(hwin.flatten(), 0.999)) \
                + float(win.std())
            if best is None or score > best[0]:
                best = (score, i, j)
    _, ci, cj = best
    R["crop"] = [ci, cj, CROP]
    crop = lambda img: img[ci:ci + CROP, cj:cj + CROP]
    log(f"crop: rows {ci}:{ci+CROP}, cols {cj}:{cj+CROP}")

    # The row inside the crop crossing the cleanest strong edge, for D7.
    # The largest single horizontal jump is not the right criterion: in this
    # image it lands inside the fine feather barring, where every neighbor
    # differs and the profile is all texture.  Score a candidate step instead
    # by the contrast between the plateau on either side minus the roughness
    # of those plateaus, which rewards an isolated step between two flat runs.
    PAD = 10
    win = x_true[ci:ci + CROP, cj:cj + CROP]
    best_row, best_score = 0, -1e9
    for i in range(CROP):
        row = win[i]
        for j in range(PAD, CROP - PAD - 1):
            left, right = row[j - PAD:j], row[j + 1:j + 1 + PAD]
            score = (float((right.mean() - left.mean()).abs())
                     - float(left.std()) - float(right.std()))
            if score > best_score:
                best_score, best_row = score, i
    prof_row = best_row
    R["profile_score"] = best_score
    R["profile_row_in_crop"] = prof_row
    R["profile_row_in_image"] = ci + prof_row
    log(f"edge-profile row: {prof_row} within the crop "
        f"(row {ci+prof_row} of the image)")

    # --- run R1 to R6 ------------------------------------------------------
    results = {}
    for tag, prior, T_val, s_val, label in RUNS:
        t0 = time.perf_counter()
        x_hat, hist = reconstruct(y, a, SIGMA_W, s_val, P, Q, T_val,
                                  NUM_ITERS, OMEGA)
        elapsed = time.perf_counter() - t0
        rises = [n for n in range(len(hist) - 1) if hist[n + 1] > hist[n]]
        results[tag] = {"prior": prior, "T": T_val, "sigma_x": s_val,
                        "label": label, "rmse": rmse(x_hat, x_true),
                        "final_cost": hist[-1], "initial_cost": hist[0],
                        "seconds": elapsed, "monotone": len(rises) == 0,
                        "rises": rises}
        torch.save(x_hat, f"{FIGS}/{tag}.pt")
        if tag == "R2":
            R["r2_cost_history"] = hist
        log(f"{tag} {prior:13s} T={T_val:5.1f} sigma_x={s_val:<6} "
            f"RMSE {results[tag]['rmse']:.6f}  final cost "
            f"{hist[-1]:.6e}  {elapsed:6.2f}s  "
            f"monotone={results[tag]['monotone']}")
    R["runs"] = results
    load = lambda tag: torch.load(f"{FIGS}/{tag}.pt", weights_only=False)

    # --- D5: true cost against iteration for the baseline QGGMRF (R2) -----
    hist = R["r2_cost_history"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(range(len(hist)), hist, lw=1.8)
    axes[0].set_xlabel("iteration $n$")
    axes[0].set_ylabel("true cost $f(x^{(n)})$")
    axes[0].set_title("(a) true cost", fontsize=10)
    drop = [hist[n] - hist[n + 1] for n in range(len(hist) - 1)]
    axes[1].semilogy(range(1, len(hist)), drop, lw=1.8, color="crimson")
    axes[1].set_xlabel("iteration $n$")
    axes[1].set_ylabel(r"$f(x^{(n-1)}) - f(x^{(n)})$")
    axes[1].set_title("(b) per-iteration decrease (log axis: all positive)",
                      fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(r"R2 baseline QGGMRF, $T=1$, $\sigma_x=0.020$, "
                 r"$\omega=1$, $N=50$", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig_d5_cost.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    R["r2_min_decrease"] = min(drop)
    log(f"R2 smallest single-iteration decrease: {min(drop):.6e} "
        f"(positive means monotone)")

    # --- D6: four full images and four crops -------------------------------
    panels = [(x_true, r"$x_{\mathrm{true}}$"),
              (y, rf"$y$  (RMSE {R['rmse_y']:.4f})"),
              (load("R1"), rf"R1 Gaussian MRF, $\sigma_x=0.036$ "
                           rf"(RMSE {results['R1']['rmse']:.4f})"),
              (load("R2"), rf"R2 QGGMRF, $\sigma_x=0.020$ "
                           rf"(RMSE {results['R2']['rmse']:.4f})")]
    for name, extract in (("full", lambda im: im), ("crop", crop)):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.2) if name == "full"
                                 else (8, 8.4), layout="constrained")
        for ax, (img, title) in zip(axes.flat, panels):
            show(ax, extract(img).clamp(0, 1), title)
        suffix = "" if name == "full" else \
            f"   crop rows {ci}:{ci+CROP}, cols {cj}:{cj+CROP}"
        fig.suptitle(f"D6: {name} images, same gray scale over [0,1]{suffix}",
                     fontsize=11)
        fig.savefig(f"{FIGS}/fig_d6_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # --- D7: edge profile --------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = np.arange(CROP)
    ax.plot(cols, crop(x_true)[prof_row].numpy(), lw=2.0, color="k",
            label=r"$x_{\mathrm{true}}$")
    ax.plot(cols, crop(load("R1"))[prof_row].numpy(), lw=1.6,
            label=r"R1 Gaussian MRF, $\sigma_x=0.036$")
    ax.plot(cols, crop(load("R2"))[prof_row].numpy(), lw=1.6, ls="--",
            color="crimson", label=r"R2 QGGMRF, $\sigma_x=0.020$")
    ax.set_xlabel(f"column within the crop (image row {ci+prof_row})")
    ax.set_ylabel("pixel value")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    ax.set_title("D7: edge profile across a strong edge", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig_d7_profile.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- D8: the sigma_x study --------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.0), layout="constrained")
    for row, (prior, tags) in enumerate((("QGGMRF", ("R3", "R2", "R4")),
                                         ("Gaussian MRF", ("R5", "R1", "R6")))):
        for ax, tag in zip(axes[row], tags):
            res = results[tag]
            show(ax, crop(load(tag)).clamp(0, 1),
                 rf"{tag} {prior}, $\sigma_x={res['sigma_x']}$"
                 "\n"
                 rf"({res['label']}),  RMSE {res['rmse']:.4f}")
    fig.suptitle(rf"D8: $\sigma_x$ study on the {CROP}$\times${CROP} crop "
                 rf"(rows {ci}:{ci+CROP}, cols {cj}:{cj+CROP})", fontsize=11)
    fig.savefig(f"{FIGS}/fig_d8_sigma_study.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- D9: the summed surrogate weights at the final iteration of R2 ----
    b_sum = surrogate_weights(load("R2"), 0.020, P, Q, 1.0).sum(dim=0)
    lo, hi = float(b_sum.min()), float(b_sum.max())
    R["d9_range"] = [lo, hi]
    R["d9_display_range"] = [0.0, float(torch.quantile(b_sum.flatten(), 0.99))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, (img, ttl) in zip(axes, (
            (b_sum, "full image"), (crop(b_sum), f"the {CROP}x{CROP} crop"))):
        im = ax.imshow(img.numpy(), cmap="inferno",
                       vmin=R["d9_display_range"][0],
                       vmax=R["d9_display_range"][1])
        ax.set_title(ttl, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.035)
    fig.suptitle(r"D9: $\sum_{r \in \partial s} \tilde b_{s,r}$ at the final "
                 rf"iteration of R2.  Display range "
                 rf"[{R['d9_display_range'][0]:.1f}, "
                 rf"{R['d9_display_range'][1]:.1f}]; "
                 rf"actual range [{lo:.1f}, {hi:.1f}]", fontsize=10)
    fig.savefig(f"{FIGS}/fig_d9_weights.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"D9 summed surrogate weights: actual range [{lo:.2f}, {hi:.2f}], "
        f"displayed over [{R['d9_display_range'][0]:.2f}, "
        f"{R['d9_display_range'][1]:.2f}]")

    # --- extra check: autograd gradient vs the closed form of eq (16) -----
    probe = load("R2")
    ga = true_gradient(probe, y, a, SIGMA_W, 0.020, P, Q, 1.0)
    gc = analytic_gradient(probe, y, a, SIGMA_W, 0.020, P, Q, 1.0)
    R["chk_grad_vs_eq16"] = ((ga - gc).abs().max() / ga.abs().max()).item()
    log(f"autograd gradient vs closed form eq (16): "
        f"{R['chk_grad_vs_eq16']:.3e}")

# ---------------------------------------------------------------------------

with open("results.txt", "w") as f:
    f.write("\n".join(log_lines) + "\n")
with open("results.json", "w") as f:
    json.dump(R, f, indent=2)
log("")
log("wrote results.txt, results.json, and figures/")
