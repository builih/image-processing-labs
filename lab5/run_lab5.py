"""ECE 60141 Lab 5: experiment driver.

Imports lab5.py and runs every experiment in the lab:

  Part A  the checks and D1          (Tasks 7a, 7b)
  Part B  the direct Lab 4 MAP       (the D3 reference)
  Part C  D3, D4, and the two extra measurements behind D9 questions 2 and 4
  Part D  D5 to D8                   (the DRUNet experiments)

Part D needs the pretrained DRUNet weights, about 130 MB from huggingface.co,
downloaded on first use by `pip install deepinv`.  If they are unavailable the
part is skipped with a message and everything else still runs.

Every expensive result is cached under cache/ , keyed by the parameters that
produced it, so re-running only computes what is missing or what a parameter
change has invalidated.  Pass --force to recompute everything.

Usage:  python run_lab5.py [--force]
"""

import hashlib
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# Support both layouts: everything flat in one folder, or a per-lab repo
#   image-processing-labs/{lab3,lab4,lab5}/
# where lab3.py and lab4.py sit in sibling directories.  Adding them to
# sys.path here, before lab5 is imported, is enough for lab5.py's own
# `import lab4` and lab4.py's `from lab3 import ...` to resolve too, so no
# path handling leaks into the submitted modules.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _sib in ("lab4", "lab3"):
    _p = os.path.join(os.path.dirname(_HERE), _sib)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import lab3
    import lab4
    import lab5
except ModuleNotFoundError as exc:                        # noqa: BLE001
    sys.exit(
        f"\nMissing module: {exc.name}.py\n\n"
        "run_lab5.py needs three files beside it:\n"
        "  lab5.py   the Lab 5 functions (this is also what you submit)\n"
        "  lab4.py   the QGGMRF potential and neighbor machinery it reuses\n"
        "  lab3.py   forward, adjoint and load_pgm\n\n"
        "Either put all three beside run_lab5.py, or run it from a repo laid\n"
        "out as image-processing-labs/{lab3,lab4,lab5}/ with each module in\n"
        "its own folder.\n")

# ---------------------------------------------------------------------------
# Configuration -- every number from the handout's parameter table
# ---------------------------------------------------------------------------

SEED = 0
DATA, FIGS = "data", "figures"
P, Q, T = 2.0, 1.2, 1.0        # QGGMRF shape, fixed for the whole lab
SIGMA_W = 0.02                 # noise std, and the level f assumes
SIGMA_X = 0.020                # the Lab 4 value (its run R2)
SIGMA_N = 0.05                 # denoiser proximal parameter, D3 and D4
OUTER, INNER = 100, 20
SP_SWEEP = [0.025, 0.05, 0.10]
SP_MATCH = 0.05                # the D3 setting, where sigma_p = sigma_n
MAP_ITERS = 400                # Lab 4 MAP run to convergence for the D3 test
MAP_ITERS_LAB4 = 50            # what Lab 4 itself submitted (its run R2)
CROP = (192, 96, 128)          # the same crop as the Lab 4 report

# Part D, the DRUNet experiments
D5_SP, D5_SN, D5_ITERS = 0.05, 0.03, 50
D6_SP_SWEEP = [0.025, 0.05, 0.10]
D7_SP, D7_SN = 0.05, 0.03          # sigma_p above sqrt(2) sigma_w: unstable
D8_SP, D8_SN = 0.025, 0.015        # both halved: same ratio, now stable

CACHE = "cache"
FORCE = "--force" in sys.argv
os.makedirs(FIGS, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
R, log_lines = {}, []


PRIOR_PARAMS = dict(sx=SIGMA_X, p=P, q=Q, T=T, sw=SIGMA_W, seed=SEED)


def cached(name, params, fn):
    """Return fn(), reusing cache/<name>.pt when it was built from the same
    parameters.  Keyed per entry, so changing a Part D knob does not throw
    away Part C."""
    sig = hashlib.sha256(
        json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    path = os.path.join(CACHE, name + ".pt")
    if os.path.exists(path) and not FORCE:
        blob = torch.load(path, weights_only=False)
        if blob.get("sig") == sig:
            log(f"  [cached] {name}")
            return blob["val"]
        log(f"  [parameters changed, recomputing] {name}")
    val = fn()
    torch.save({"sig": sig, "val": val}, path)
    return val


def log(line=""):
    print(line, flush=True)
    log_lines.append(str(line))


def rmse(u, w):
    return torch.sqrt(((u - w) ** 2).mean()).item()


def show(ax, img, title):
    ax.imshow(img.detach().numpy(), cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


ci, cj, cs = CROP
crop = lambda im: im[ci:ci + cs, cj:cj + cs]

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

x_true = lab5.load_pgm(f"{DATA}/kodim23.pgm")
a = torch.tensor(np.loadtxt(f"{DATA}/levin09_kernel1.txt"), dtype=torch.float64)
H, W = x_true.shape
a_hat = lab5.kernel_dft(a, (H, W))

torch.manual_seed(SEED)
y = lab3.forward(x_true, a) + SIGMA_W * torch.randn(H, W, dtype=torch.float64)

R.update({"seed": SEED, "H": H, "W": W, "crop": list(CROP),
          "sigma_w": SIGMA_W, "sigma_x": SIGMA_X, "sigma_n": SIGMA_N,
          "p": P, "q": Q, "T": T, "outer": OUTER, "inner": INNER,
          "rmse_y": rmse(y, x_true)})

log("=" * 72)
log(f"Lab 5.  image {H}x{W}, kernel {tuple(a.shape)} sum {a.sum():.12f}, "
    f"seed {SEED}")
log(f"crop rows {ci}:{ci+cs}, cols {cj}:{cj+cs}  (same crop as the Lab 4 report)")
log(f"RMSE of y against x_true: {R['rmse_y']:.6f}")
log("=" * 72)

# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

torch.manual_seed(SEED)
u_rand = torch.randn(H, W, dtype=torch.float64)

R["chk_dft_forward"] = (torch.fft.ifft2(torch.fft.fft2(u_rand) * a_hat).real
                        - lab3.forward(u_rand, a)).abs().max().item()
R["chk_dft_adjoint"] = (torch.fft.ifft2(a_hat.conj()
                                        * torch.fft.fft2(u_rand)).real
                        - lab3.adjoint(u_rand, a)).abs().max().item()

# prox_data really is the proximal map: its stationarity condition holds
v_probe = 0.5 + 0.1 * torch.randn(H, W, dtype=torch.float64)
f_probe = lab5.prox_data(v_probe, y, a_hat, SIGMA_W, SP_MATCH)
stat = (lab3.adjoint(lab3.forward(f_probe, a) - y, a) / SIGMA_W ** 2
        + (f_probe - v_probe) / SP_MATCH ** 2)
R["chk_prox_stationarity"] = (stat.abs().max()
                              / (f_probe.abs().max() / SP_MATCH ** 2)).item()

# the QGGMRF prox gradient used inside the inner solve, against autograd
z = 0.5 + 0.1 * torch.randn(64, 96, dtype=torch.float64)
vz = 0.5 + 0.1 * torch.randn(64, 96, dtype=torch.float64)
zl = z.detach().clone().requires_grad_(True)
g_auto = torch.autograd.grad(
    lab5.qggmrf_prox_cost(zl, vz, SIGMA_N, SIGMA_X, P, Q, T), zl)[0]
g_mine = (z - vz) / SIGMA_N ** 2 + lab5.qggmrf_prior_grad(z, SIGMA_X, P, Q, T)
R["chk_prox_grad"] = ((g_auto - g_mine).abs().max()
                      / g_auto.abs().max()).item()

log("\n--- checks ---")
log(f"DFT forward vs lab3.forward (Task 7a)   {R['chk_dft_forward']:.3e}")
log(f"DFT adjoint vs lab3.adjoint             {R['chk_dft_adjoint']:.3e}")
log(f"prox_data stationarity (relative)       {R['chk_prox_stationarity']:.3e}")
log(f"QGGMRF prox grad: analytic vs autograd  {R['chk_prox_grad']:.3e}")

# ---------------------------------------------------------------------------
# D1, Task 7b: what F does on its own
# ---------------------------------------------------------------------------

panels = [(y, rf"$y$   (RMSE {R['rmse_y']:.4f})")]
for sp in (0.01, 1.0):
    fv = lab5.prox_data(y, y, a_hat, SIGMA_W, sp)
    R[f"rmse_F_y_sp{sp}"] = rmse(fv, x_true)
    R[f"datafit_F_y_sp{sp}"] = rmse(lab3.forward(fv, a), y)
    panels.append((fv, rf"$F(y)$, $\sigma_p={sp}$   "
                       rf"(RMSE {R[f'rmse_F_y_sp{sp}']:.4f})"))
R["datafit_y"] = rmse(lab3.forward(y, a), y)

fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), layout="constrained")
for ax, (img, ttl) in zip(axes, panels):
    show(ax, img.clamp(0, 1), ttl)
fig.suptitle(r"D1: the forward-model proximal map $F$ applied to $y$, "
             r"same gray scale over $[0,1]$", fontsize=11)
fig.savefig(f"{FIGS}/fig_d1_prox.png", dpi=150, bbox_inches="tight")
plt.close(fig)

log("\n--- D1, Task 7b ---")
log(f"RMSE against x_true:  y {R['rmse_y']:.6f}, "
    f"F(y) sp=0.01 {R['rmse_F_y_sp0.01']:.6f}, "
    f"F(y) sp=1.0 {R['rmse_F_y_sp1.0']:.6f}")
log(f"data misfit ||A u - y||_rms:  y {R['datafit_y']:.6f}, "
    f"F(y) sp=0.01 {R['datafit_F_y_sp0.01']:.6f}, "
    f"F(y) sp=1.0 {R['datafit_F_y_sp1.0']:.6f}")

# ---------------------------------------------------------------------------
# The direct Lab 4 MAP, the reference for D3
# ---------------------------------------------------------------------------

log("\n--- Part B: the direct Lab 4 MAP (the D3 reference) ---")
t0 = time.perf_counter()
x_map, map_hist = cached(
    "map", dict(iters=MAP_ITERS, **PRIOR_PARAMS),
    lambda: lab4.reconstruct(y, a, SIGMA_W, SIGMA_X, P, Q, T, MAP_ITERS, 1.0))
R["map_seconds"] = time.perf_counter() - t0
R["rmse_map"] = rmse(x_map, x_true)
R["map_cost_final"] = map_hist[-1]
R["map_cost_at_50"] = map_hist[MAP_ITERS_LAB4]
x_map50, _ = cached(
    "map50", dict(iters=MAP_ITERS_LAB4, **PRIOR_PARAMS),
    lambda: lab4.reconstruct(y, a, SIGMA_W, SIGMA_X, P, Q, T,
                             MAP_ITERS_LAB4, 1.0))
R["rmse_map50"] = rmse(x_map50, x_true)
R["rms_map50_vs_map"] = rmse(x_map50, x_map)
torch.save(x_map, f"{FIGS}/x_map.pt")
log(f"MAP at {MAP_ITERS} iters: RMSE {R['rmse_map']:.6f}, "
    f"cost {R['map_cost_final']:.6e}  ({R['map_seconds']:.0f}s)")
log(f"MAP at {MAP_ITERS_LAB4} iters (the Lab 4 R2 submission): "
    f"RMSE {R['rmse_map50']:.6f}, cost {R['map_cost_at_50']:.6e}")
log(f"RMS difference between the 50-iteration and converged MAP: "
    f"{R['rms_map50_vs_map']:.3e}")

# ---------------------------------------------------------------------------
# D3 and D4: the sigma_p sweep (sigma_p = SP_MATCH is also the D3 run)
# ---------------------------------------------------------------------------

log("\n--- Part C: D3 and D4, PnP-ADMM with the QGGMRF proximal map ---")
sweep = {}
for sp in SP_SWEEP:
    t0 = time.perf_counter()
    x_pnp, hist = cached(
        f"pnp_sp{sp}", dict(sp=sp, sn=SIGMA_N, outer=OUTER, inner=INNER,
                            **PRIOR_PARAMS),
        lambda sp=sp: lab5.pnp_qggmrf_map(y, a_hat, SIGMA_W, sp, SIGMA_N,
                                          SIGMA_X, P, Q, T, OUTER, INNER))
    sweep[str(sp)] = {
        "sigma_p": sp, "prior_weight": SIGMA_N ** 2 / sp ** 2,
        "rmse": rmse(x_pnp, x_true), "rms_vs_map": rmse(x_pnp, x_map),
        "rms_vs_map50": rmse(x_pnp, x_map50),
        "residual_final": hist[-1], "seconds": time.perf_counter() - t0,
        "history": hist}
    torch.save(x_pnp, f"{FIGS}/x_pnp_sp{sp}.pt")
    s = sweep[str(sp)]
    log(f"sigma_p={sp:<6} prior weight sn^2/sp^2={s['prior_weight']:.2f}  "
        f"RMSE {s['rmse']:.6f}  RMS vs MAP {s['rms_vs_map']:.3e}  "
        f"residual {s['residual_final']:.3e}  ({s['seconds']:.0f}s)")
R["sweep"] = sweep
x_pnp_match = torch.load(f"{FIGS}/x_pnp_sp{SP_MATCH}.pt", weights_only=False)

# --- D3 figures ---
quad = [(x_true, r"$x_{\mathrm{true}}$"),
        (y, rf"$y$   (RMSE {R['rmse_y']:.4f})"),
        (x_pnp_match, rf"QGGMRF-PnP, $\sigma_p=\sigma_n=0.05$   "
                      rf"(RMSE {sweep[str(SP_MATCH)]['rmse']:.4f})"),
        (x_map, rf"direct Lab 4 MAP   (RMSE {R['rmse_map']:.4f})")]
for name, extract, size in (("full", lambda im: im, (11, 8.2)),
                            ("crop", crop, (8, 8.4))):
    fig, axes = plt.subplots(2, 2, figsize=size, layout="constrained")
    for ax, (img, ttl) in zip(axes.flat, quad):
        show(ax, extract(img).clamp(0, 1), ttl)
    extra = "" if name == "full" else \
        f"   crop rows {ci}:{ci+cs}, cols {cj}:{cj+cs}"
    fig.suptitle(f"D3: PnP-ADMM reproduces the Lab 4 MAP, {name} images{extra}",
                 fontsize=11)
    fig.savefig(f"{FIGS}/fig_d3_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

# --- D4 figure: the three sweep crops ---
fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
for ax, sp in zip(axes, SP_SWEEP):
    s = sweep[str(sp)]
    img = torch.load(f"{FIGS}/x_pnp_sp{sp}.pt", weights_only=False)
    show(ax, crop(img).clamp(0, 1),
         rf"$\sigma_p={sp}$,  prior weight {s['prior_weight']:.2f}"
         "\n"
         rf"RMSE {s['rmse']:.4f}")
fig.suptitle(rf"D4: $\sigma_p$ sweep at fixed $\sigma_n={SIGMA_N}$, "
             rf"crop rows {ci}:{ci+cs}, cols {cj}:{cj+cs}", fontsize=11)
fig.savefig(f"{FIGS}/fig_d4_sweep.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# D9 question 2: what halving the inner iterations does to the residual
# ---------------------------------------------------------------------------

log("\n--- D9 question 2: inner-iteration experiment ---")
R["inner_study"] = {}
for ni in (INNER // 2, INNER):
    if ni == INNER:
        hist = sweep[str(SP_MATCH)]["history"]
        xi = x_pnp_match
    else:
        xi, hist = cached(
            f"pnp_inner{ni}", dict(sp=SP_MATCH, sn=SIGMA_N, outer=OUTER,
                                   inner=ni, **PRIOR_PARAMS),
            lambda ni=ni: lab5.pnp_qggmrf_map(y, a_hat, SIGMA_W, SP_MATCH,
                                              SIGMA_N, SIGMA_X, P, Q, T,
                                              OUTER, ni))
    R["inner_study"][str(ni)] = {"history": hist, "final": hist[-1],
                                 "rmse": rmse(xi, x_true),
                                 "rms_vs_map": rmse(xi, x_map)}
    log(f"inner_iters={ni:<3} final residual {hist[-1]:.3e}  "
        f"RMSE {rmse(xi, x_true):.6f}  RMS vs MAP {rmse(xi, x_map):.3e}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
for sp in SP_SWEEP:
    h = sweep[str(sp)]["history"]
    axes[0].semilogy(range(1, len(h) + 1), h, lw=1.5,
                     label=rf"$\sigma_p={sp}$")
axes[0].set_title(r"(a) $\sigma_p$ sweep, $\sigma_n=0.05$", fontsize=10)
for ni, st in R["inner_study"].items():
    axes[1].semilogy(range(1, len(st["history"]) + 1), st["history"], lw=1.5,
                     label=f"inner_iters = {ni}")
axes[1].set_title("(b) inner iterations, $\\sigma_p=\\sigma_n=0.05$",
                  fontsize=10)
for ax in axes:
    ax.set_xlabel("outer PnP iteration")
    ax.set_ylabel(r"$\|x-v\| / \|x\|$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
fig.suptitle("Equilibrium residual, QGGMRF-PnP", fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_residual.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------------------
# Part C: the warm start, behind D9 questions 1 and 2
#
# pnp_qggmrf_map warm-starts each inner solve from the previous iteration's
# output.  The generic pnp_admm with denoise_qggmrf is the identical loop with
# a cold start, so running both isolates the warm start.
# ---------------------------------------------------------------------------

log("\n--- Part C: warm start against cold start (D9 question 2) ---")
R["cold_study"] = {}
for ni in (INNER // 2, INNER):
    xc, hc = cached(
        f"pnp_cold{ni}",
        dict(sp=SP_MATCH, sn=SIGMA_N, outer=OUTER, inner=ni, cold=True,
             **PRIOR_PARAMS),
        lambda ni=ni: lab5.pnp_admm(
            y, a_hat,
            lambda z: lab5.denoise_qggmrf(z, SIGMA_N, SIGMA_X, P, Q, T, ni),
            SIGMA_W, SP_MATCH, OUTER))
    R["cold_study"][str(ni)] = {"history": hc, "final": hc[-1],
                                "rmse": rmse(xc, x_true),
                                "rms_vs_map": rmse(xc, x_map)}
    log(f"cold start, inner={ni:<3} residual {hc[-1]:.3e}  "
        f"RMSE {rmse(xc, x_true):.6f}  RMS vs MAP {rmse(xc, x_map):.3e}")

# ---------------------------------------------------------------------------
# Part C: the mean denoiser, behind D9 question 4
# ---------------------------------------------------------------------------

log("\n--- Part C: the mean denoiser (D9 question 4) ---")
xmean, hmean = cached(
    "mean_denoiser", dict(sp=SP_MATCH, iters=200, sw=SIGMA_W, seed=SEED),
    lambda: lab5.pnp_admm(y, a_hat, lambda z: torch.full_like(z, z.mean()),
                          SIGMA_W, SP_MATCH, 200))
R["mean_denoiser"] = {"final_residual": hmean[-1], "std": xmean.std().item(),
                      "mean": xmean.mean().item(), "y_mean": y.mean().item(),
                      "rmse": rmse(xmean, x_true)}
log(f"residual {hmean[0]:.3e} -> {hmean[-1]:.3e};  final image constant at "
    f"{xmean.mean():.6f} (std {xmean.std():.1e}), RMSE "
    f"{rmse(xmean, x_true):.6f}")

# ---------------------------------------------------------------------------
# Part D: the DRUNet experiments, D5 to D8
# ---------------------------------------------------------------------------

log("")
log("=" * 72)
try:
    lab5.load_drunet()
    have_drunet = True
    log("Part D: DRUNet loaded")
except Exception as exc:                                  # noqa: BLE001
    have_drunet = False
    msg = f"{type(exc).__name__}: {exc}"
    low = msg.lower()
    log("Part D SKIPPED.")
    log(f"  {msg[:200]}")
    if "torchvision" in low or "operator" in low and "does not exist" in low:
        log("  This is a torch / torchvision version mismatch, not a download")
        log("  problem: torchvision's compiled ops failed to register against")
        log("  the installed torch.  Check the pair with")
        log("    python -c \"import torch,torchvision;"
            " print(torch.__version__, torchvision.__version__)\"")
        log("  and reinstall both together, e.g.")
        log("    pip install --force-reinstall torch torchvision \\")
        log("        --index-url https://download.pytorch.org/whl/cpu")
    elif isinstance(exc, ModuleNotFoundError):
        log("  Install it with `pip install deepinv`.")
    elif any(k in low for k in ("download", "urlopen", "connect", "403",
                                "tunnel", "ssl", "timed out")):
        log("  The weights could not be downloaded from huggingface.co.")
        log("  Check the network, or allow that host, then re-run.")
    else:
        log("  Install with `pip install deepinv`; the weights download on")
        log("  first use.")
    log("  Everything above is unaffected and already written out.")
log("=" * 72)

if have_drunet:
    bound = float(np.sqrt(2) * SIGMA_W)
    R["stability_bound"] = bound
    log(f"PnP-PG stability bound sqrt(2)*sigma_w = {bound:.5f}")
    dnn = lambda sn: (lambda z: lab5.denoise_dnn(z, sn))

    # --- D5 ---------------------------------------------------------------
    log("\n--- D5: PnP-ADMM with DRUNet ---")
    t0 = time.perf_counter()
    x_d5, hist_d5 = cached(
        "drunet_d5", dict(sp=D5_SP, sn=D5_SN, iters=D5_ITERS, sw=SIGMA_W,
                          seed=SEED),
        lambda: lab5.pnp_admm(y, a_hat, dnn(D5_SN), SIGMA_W, D5_SP, D5_ITERS))
    R["d5"] = {"sigma_p": D5_SP, "sigma_n": D5_SN, "rmse": rmse(x_d5, x_true),
               "history": hist_d5, "seconds": time.perf_counter() - t0}
    log(f"RMSE {R['d5']['rmse']:.6f}  final residual {hist_d5[-1]:.3e}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), layout="constrained")
    for ax, (img, ttl) in zip(axes, [
            (y, rf"$y$  (RMSE {R['rmse_y']:.4f})"),
            (x_d5, rf"DRUNet-PnP  (RMSE {R['d5']['rmse']:.4f})"),
            (x_map, rf"Lab 4 MAP  (RMSE {R['rmse_map']:.4f})")]):
        show(ax, img.clamp(0, 1), ttl)
    fig.suptitle(rf"D5: PnP-ADMM with DRUNet, $\sigma_p={D5_SP}$, "
                 rf"$\sigma_n={D5_SN}$, {D5_ITERS} iterations", fontsize=11)
    fig.savefig(f"{FIGS}/fig_d5_full.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8, 8.4), layout="constrained")
    for ax, (img, ttl) in zip(axes.flat, [
            (x_true, r"$x_{\mathrm{true}}$"),
            (y, rf"$y$  (RMSE {R['rmse_y']:.4f})"),
            (x_d5, rf"DRUNet-PnP  (RMSE {R['d5']['rmse']:.4f})"),
            (x_map, rf"Lab 4 MAP  (RMSE {R['rmse_map']:.4f})")]):
        show(ax, crop(img).clamp(0, 1), ttl)
    fig.suptitle(f"D5: crop, rows {ci}:{ci+cs}, cols {cj}:{cj+cs}", fontsize=11)
    fig.savefig(f"{FIGS}/fig_d5_crop.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.semilogy(range(1, len(hist_d5) + 1), hist_d5, lw=1.7)
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$\|x-v\| / \|x\|$")
    ax.set_title("D5: equilibrium residual, PnP-ADMM with DRUNet", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig_d5_residual.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- D6 ---------------------------------------------------------------
    log("\n--- D6: the DRUNet sigma_p sweep ---")
    R["d6"] = {}
    for sp in D6_SP_SWEEP:
        if sp == D5_SP:
            xs, hs = x_d5, hist_d5
        else:
            xs, hs = cached(
                f"drunet_d6_sp{sp}", dict(sp=sp, sn=D5_SN, iters=D5_ITERS,
                                          sw=SIGMA_W, seed=SEED),
                lambda sp=sp: lab5.pnp_admm(y, a_hat, dnn(D5_SN), SIGMA_W, sp,
                                            D5_ITERS))
        R["d6"][str(sp)] = {"sigma_p": sp, "rmse": rmse(xs, x_true),
                            "residual_final": hs[-1]}
        torch.save(xs, f"{FIGS}/x_d6_sp{sp}.pt")
        log(f"sigma_p={sp:<6} RMSE {R['d6'][str(sp)]['rmse']:.6f}  "
            f"residual {hs[-1]:.3e}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
    for ax, sp in zip(axes, D6_SP_SWEEP):
        img = torch.load(f"{FIGS}/x_d6_sp{sp}.pt", weights_only=False)
        show(ax, crop(img).clamp(0, 1),
             rf"$\sigma_p={sp}$,  RMSE {R['d6'][str(sp)]['rmse']:.4f}")
    fig.suptitle(rf"D6: DRUNet $\sigma_p$ sweep at fixed $\sigma_n={D5_SN}$, "
                 rf"crop rows {ci}:{ci+cs}, cols {cj}:{cj+cs}", fontsize=11)
    fig.savefig(f"{FIGS}/fig_d6_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- D7 and D8 --------------------------------------------------------
    log("\n--- D7 and D8: proximal-gradient PnP ---")
    R["pg"] = {}
    for tag, sp, sn in (("d7", D7_SP, D7_SN), ("d8", D8_SP, D8_SN)):
        xg, hg = cached(
            f"drunet_{tag}", dict(sp=sp, sn=sn, iters=D5_ITERS, sw=SIGMA_W,
                                  seed=SEED, alg="pg"),
            lambda sp=sp, sn=sn: lab5.pnp_prox_grad(y, a_hat, dnn(sn),
                                                    SIGMA_W, sp, D5_ITERS))
        finite = bool(torch.isfinite(xg).all())
        R["pg"][tag] = {"sigma_p": sp, "sigma_n": sn, "ratio": sn ** 2 / sp ** 2,
                        "stable_by_bound": bool(sp <= bound), "history": hg,
                        "all_finite": finite,
                        "rmse": rmse(xg, x_true) if finite else None,
                        "growth": hg[-1] / hg[0] if hg[0] > 0 else None}
        if finite:
            torch.save(xg, f"{FIGS}/x_{tag}.pt")
        log(f"{tag.upper()}  sigma_p={sp}, sigma_n={sn}, ratio "
            f"{sn**2/sp**2:.3f}, sigma_p<=sqrt(2)sigma_w: {sp <= bound}")
        log(f"      residual {hg[0]:.3e} -> {hg[-1]:.3e}  "
            f"(x{hg[-1]/hg[0]:.3g})   RMSE "
            f"{('%.6f' % rmse(xg, x_true)) if finite else 'not finite'}")

    h7 = R["pg"]["d7"]["history"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.semilogy(range(1, len(h7) + 1), h7, lw=1.7, color="crimson",
                label=rf"$\sigma_p={D7_SP}$, $\sigma_n={D7_SN}$ (unstable)")
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$\|x-x_{\mathrm{prev}}\| / \|x\|$")
    ax.set_title("D7: proximal-gradient PnP above the stability bound",
                 fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig_d7_diverge.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if R["pg"]["d8"]["all_finite"]:
        x_d8 = torch.load(f"{FIGS}/x_d8.pt", weights_only=False)
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6), layout="constrained")
        show(axes[0], crop(x_d8).clamp(0, 1),
             rf"PnP-PG, $\sigma_p={D8_SP}$, $\sigma_n={D8_SN}$"
             "\n" rf"RMSE {R['pg']['d8']['rmse']:.4f}")
        show(axes[1], crop(x_d5).clamp(0, 1),
             rf"PnP-ADMM (D5), $\sigma_p={D5_SP}$, $\sigma_n={D5_SN}$"
             "\n" rf"RMSE {R['d5']['rmse']:.4f}")
        fig.suptitle(f"D8: crop, rows {ci}:{ci+cs}, cols {cj}:{cj+cs}",
                     fontsize=11)
        fig.savefig(f"{FIGS}/fig_d8_crop.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    h8 = R["pg"]["d8"]["history"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.semilogy(range(1, len(h8) + 1), h8, lw=1.7,
                label=r"PnP-PG, $\|x-x_{\mathrm{prev}}\|/\|x\|$")
    ax.semilogy(range(1, len(hist_d5) + 1), hist_d5, lw=1.7, ls="--",
                color="crimson", label=r"PnP-ADMM (D5), $\|x-v\|/\|x\|$")
    ax.set_xlabel("iteration")
    ax.set_ylabel("convergence measure")
    ax.set_title("D8: proximal-gradient PnP against PnP-ADMM", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig_d8_residual.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------------------

with open("results.txt", "w") as f:
    f.write("\n".join(log_lines) + "\n")
with open("results.json", "w") as f:
    json.dump(R, f, indent=2)
log("\nwrote results.txt, results.json, and figures/")
