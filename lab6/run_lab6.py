"""ECE 60141 Lab 6: experiment driver.

Imports lab6.py, runs the Step 7 checks and every experiment, and writes
figures/, results.txt and results.json.

Usage:  python run_lab6.py
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lab6
from lab6 import (best_permutation, e_step, estimate_order, generate_data,
                  hard_labels, log_likelihood, m_step, mdl, mdl_penalty,
                  merge_closest, num_parameters, run_em)

SEED = 0
FIGS = "figures"
N_ITERS = 20
MAX_ORDER = 9
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
          "tab:brown", "tab:pink", "tab:olive", "tab:cyan"]

os.makedirs(FIGS, exist_ok=True)
R, log_lines = {}, []


def log(line=""):
    print(line, flush=True)
    log_lines.append(str(line))


def scatter(ax, Y, labels, means=None, title=""):
    for m in range(int(labels.max()) + 1):
        sel = labels == m
        ax.scatter(Y[sel, 0], Y[sel, 1], s=8, alpha=0.65,
                   color=COLORS[m % len(COLORS)], label=f"class {m}")
    if means is not None:
        ax.scatter(means[:, 0], means[:, 1], marker="X", s=130, c="k",
                   zorder=5)
        ax.scatter(means[:, 0], means[:, 1], marker="X", s=70, c="yellow",
                   zorder=6)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=9)


# ===========================================================================
# Step 4 and D1: the data
# ===========================================================================

Y, x_true = generate_data(500, SEED)
N, p = Y.shape
R.update({"seed": SEED, "N": N, "p": p,
          "class_counts": np.bincount(x_true).tolist(),
          "first_three_samples": Y[:3].tolist()})

log("=" * 72)
log(f"Lab 6.  N={N}, p={p}, numpy default_rng(seed={SEED})")
log(f"class counts {np.bincount(x_true).tolist()} "
    f"(fractions {np.round(np.bincount(x_true)/N, 4).tolist()})")
log("=" * 72)

fig, ax = plt.subplots(figsize=(6.2, 5.4))
scatter(ax, Y, x_true, title="")
ax.legend(fontsize=8)
ax.set_xlabel("$y_1$")
ax.set_ylabel("$y_2$")
ax.set_title("D1: the 500 generated samples, colored by true class",
             fontsize=10)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d1_data.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# ===========================================================================
# Step 7 and D4: the four checks
# ===========================================================================

log("\n--- D4: the four Step 7 checks ---")

# ---- check 1: e_step rows sum to one, including a far-away point ---------
far = np.array([[200.0, -200.0]])
Y_plus = np.vstack([Y, far])
P_chk = e_step(Y_plus, lab6.TRUE_WEIGHTS, lab6.TRUE_MEANS,
               lab6.TRUE_COVARIANCES)
R["chk1_max_row_error"] = float(np.abs(P_chk.sum(axis=1) - 1.0).max())
R["chk1_far_row"] = P_chk[-1].tolist()
R["chk1_far_row_finite"] = bool(np.all(np.isfinite(P_chk[-1])))


def _naive_e_step(Yv, weights, means, covariances):
    """The same E-step done directly in the probability domain, as a
    demonstration of the failure Step 7 warns about."""
    dens = np.empty((len(Yv), len(weights)))
    for m in range(len(weights)):
        dev = Yv - means[m]
        inv = np.linalg.inv(covariances[m])
        quad = np.einsum("ni,ij,nj->n", dev, inv, dev)
        dens[:, m] = (weights[m]
                      / (2 * np.pi * np.sqrt(np.linalg.det(covariances[m])))
                      * np.exp(-0.5 * quad))
    return dens / dens.sum(axis=1, keepdims=True)


naive = _naive_e_step(far, lab6.TRUE_WEIGHTS, lab6.TRUE_MEANS,
                      lab6.TRUE_COVARIANCES)
R["chk1_naive_far_row"] = [None if not np.isfinite(v) else float(v)
                           for v in naive[0]]
R["chk1_naive_is_nan"] = bool(np.any(~np.isfinite(naive)))

log(f"check 1  max |row sum - 1| over {len(Y_plus)} rows: "
    f"{R['chk1_max_row_error']:.3e}")
log(f"         far point (200, -200): log-domain row "
    f"{np.round(P_chk[-1], 6).tolist()}, all finite "
    f"{R['chk1_far_row_finite']}")
log(f"         the same row computed without the log domain: {naive[0]} "
    f"-> NaN present: {R['chk1_naive_is_nan']}")

# ---- check 2: m_step on hard assignments reproduces labeled ML -----------
P_hard = np.zeros((N, 3))
P_hard[np.arange(N), x_true] = 1.0
w_hat, mu_hat, cov_hat = m_step(Y, P_hard)

w_direct = np.array([(x_true == m).mean() for m in range(3)])
mu_direct = np.array([Y[x_true == m].mean(axis=0) for m in range(3)])
cov_direct = np.array([
    (Y[x_true == m] - Y[x_true == m].mean(axis=0)).T
    @ (Y[x_true == m] - Y[x_true == m].mean(axis=0)) / (x_true == m).sum()
    for m in range(3)])

R["chk2_weights"] = float(np.abs(w_hat - w_direct).max())
R["chk2_means"] = float(np.abs(mu_hat - mu_direct).max())
R["chk2_cov_raw"] = float(np.abs(cov_hat - cov_direct).max())
R["chk2_cov_with_ridge"] = float(np.abs(
    cov_hat - (cov_direct + lab6.EPS * np.eye(p))).max())

log(f"check 2  max |weights  - labeled ML|: {R['chk2_weights']:.3e}")
log(f"         max |means    - labeled ML|: {R['chk2_means']:.3e}")
log(f"         max |cov      - labeled ML|: {R['chk2_cov_raw']:.3e}  "
    f"(this is the eps = {lab6.EPS:g} ridge)")
log(f"         max |cov - (labeled ML + eps I)|: "
    f"{R['chk2_cov_with_ridge']:.3e}")

# ---- check 3: M = 1 against a direct single Gaussian ---------------------
w1 = np.array([1.0])
mu1 = Y.mean(axis=0)[None, :]
cov1 = np.cov(Y.T, bias=True)[None, :, :]
ours = log_likelihood(Y, w1, mu1, cov1)
dev = Y - mu1[0]
inv = np.linalg.inv(cov1[0])
direct = float(np.sum(-0.5 * (p * np.log(2 * np.pi)
                              + np.log(np.linalg.det(cov1[0]))
                              + np.einsum("ni,ij,nj->n", dev, inv, dev))))
R["chk3_ours"], R["chk3_direct"] = ours, direct
R["chk3_abs_diff"] = abs(ours - direct)
R["chk3_rel_diff"] = abs(ours - direct) / abs(direct)
log(f"check 3  M=1 log likelihood: ours {ours:.10f}, direct {direct:.10f}, "
    f"|difference| {R['chk3_abs_diff']:.3e}")

# ---- check 4: monotone log likelihood, and stability at the truth --------
init_means = Y[:3].copy()
init_weights = np.full(3, 1.0 / 3)
init_covs = np.tile(np.eye(p), (3, 1, 1))
_, _, _, hist_chk = run_em(Y, init_weights, init_means, init_covs, N_ITERS)
diffs = np.diff(hist_chk)
R["chk4_largest_decrease"] = float(min(diffs.min(), 0.0))
R["chk4_all_nondecreasing"] = bool((diffs >= -1e-9).all())

w_t, mu_t, cov_t, hist_t = run_em(Y, lab6.TRUE_WEIGHTS.copy(),
                                  lab6.TRUE_MEANS.copy(),
                                  lab6.TRUE_COVARIANCES.copy(), N_ITERS)
R["chk4_true_init_mean_shift"] = float(np.abs(mu_t - lab6.TRUE_MEANS).max())
R["chk4_true_init_weight_shift"] = float(
    np.abs(w_t - lab6.TRUE_WEIGHTS).max())
R["chk4_true_init_cov_shift"] = float(
    np.abs(cov_t - lab6.TRUE_COVARIANCES).max())
log(f"check 4  largest decrease in the log likelihood over {N_ITERS} "
    f"iterations: {R['chk4_largest_decrease']:.3e}  "
    f"(nondecreasing: {R['chk4_all_nondecreasing']})")
log(f"         initialized at the truth, after {N_ITERS} iterations the "
    f"parameters move by at most")
log(f"           weights {R['chk4_true_init_weight_shift']:.4f}, "
    f"means {R['chk4_true_init_mean_shift']:.4f}, "
    f"covariances {R['chk4_true_init_cov_shift']:.4f}")


# ===========================================================================
# Step 8 and D5 to D7: the M = 3 fit
# ===========================================================================

log("\n--- D5 to D7: the M = 3 fit from the first three samples ---")
w8, mu8, cov8, hist8 = run_em(Y, init_weights, init_means, init_covs,
                              N_ITERS)
cost8 = [-v for v in hist8]
R["step8"] = {"cost_history": cost8, "final_cost": cost8[-1],
              "last_drop": cost8[-2] - cost8[-1]}

fig, ax = plt.subplots(figsize=(6.4, 4.1))
ax.plot(range(1, N_ITERS + 1), cost8[1:], "o-", ms=4, lw=1.6)
ax.set_xlabel("iteration")
ax.set_ylabel(r"cost  $-\log p(y \mid M, \theta)$")
ax.set_title(r"D5: cost against iteration, $M=3$", fontsize=10)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d5_cost.png", dpi=150, bbox_inches="tight")
plt.close(fig)
log(f"final cost {cost8[-1]:.4f}; drop over the last iteration "
    f"{R['step8']['last_drop']:.4f}")

perm = best_permutation(mu8, lab6.TRUE_MEANS)
R["step8"]["permutation"] = list(perm)
log(f"component matching (true j -> estimated perm[j]): {perm}")
rows = []
for j in range(3):
    k = perm[j]
    rows.append({"true": j, "est": int(k),
                 "pi_true": float(lab6.TRUE_WEIGHTS[j]),
                 "pi_est": float(w8[k]),
                 "mu_true": lab6.TRUE_MEANS[j].tolist(),
                 "mu_est": mu8[k].tolist(),
                 "R_true": lab6.TRUE_COVARIANCES[j].tolist(),
                 "R_est": cov8[k].tolist()})
    log(f"  true {j}: pi {lab6.TRUE_WEIGHTS[j]:.3f} vs {w8[k]:.4f}   "
        f"mu {lab6.TRUE_MEANS[j].tolist()} vs {np.round(mu8[k], 4).tolist()}")
R["step8"]["table"] = rows

P8 = e_step(Y, w8, mu8, cov8)
labels8 = hard_labels(P8)
inverse = np.empty(3, dtype=int)
for j, k in enumerate(perm):
    inverse[k] = j
mapped = inverse[labels8]
R["step8"]["disagreement"] = float((mapped != x_true).mean())
log(f"hard-label disagreement with the true labels: "
    f"{R['step8']['disagreement']:.4f}")

fig, ax = plt.subplots(figsize=(6.2, 5.4))
scatter(ax, Y, mapped, mu8, "")
ax.legend(fontsize=8)
ax.set_xlabel("$y_1$")
ax.set_ylabel("$y_2$")
ax.set_title(f"D7: hard labels, disagreement "
             f"{R['step8']['disagreement']*100:.2f}%", fontsize=10)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d7_hardlabels.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# ===========================================================================
# Step 9 and D8, D9: five random starts
# ===========================================================================

log("\n--- D8 and D9: five random starts ---")
R["step9"] = {}
fig_curves, ax_curves = plt.subplots(figsize=(7.0, 4.4))
ax_curves.plot(range(1, N_ITERS + 1), cost8[1:], "k-o", ms=3, lw=1.8,
               label="Step 8 (first three samples)")
fig_sc, axes_sc = plt.subplots(2, 3, figsize=(13.5, 8.4),
                               layout="constrained")
for s in range(5):
    idx = np.random.default_rng(s).choice(500, size=3, replace=False)
    ws, mus, covs, hs = run_em(Y, init_weights.copy(), Y[idx].copy(),
                               init_covs.copy(), N_ITERS)
    cost_s = [-v for v in hs]
    Ps = e_step(Y, ws, mus, covs)
    labs = hard_labels(Ps)
    R["step9"][str(s)] = {"idx": idx.tolist(), "final_cost": cost_s[-1],
                          "cost_history": cost_s,
                          "n_occupied": int(len(np.unique(labs)))}
    ax_curves.plot(range(1, N_ITERS + 1), cost_s[1:], "-", lw=1.3,
                   label=f"seed {s}")
    scatter(axes_sc.flat[s], Y, labs, mus,
            f"seed {s}: final cost {cost_s[-1]:.2f}, "
            f"{len(np.unique(labs))} components used")
    log(f"seed {s}: idx {idx.tolist()}  final cost {cost_s[-1]:.4f}  "
        f"components actually used {len(np.unique(labs))}")

axes_sc.flat[5].axis("off")
axes_sc.flat[5].text(0.5, 0.5,
                     f"Step 8 start\nfinal cost {cost8[-1]:.2f}",
                     ha="center", va="center", fontsize=11)
fig_sc.suptitle("D9: the five random starts, colored by hard label",
                fontsize=11)
fig_sc.savefig(f"{FIGS}/fig_d9_starts.png", dpi=150, bbox_inches="tight")
plt.close(fig_sc)

ax_curves.set_xlabel("iteration")
ax_curves.set_ylabel(r"cost  $-\log p(y \mid M, \theta)$")
ax_curves.set_title("D8: six cost curves, $M=3$", fontsize=10)
ax_curves.grid(alpha=0.3)
ax_curves.legend(fontsize=8, loc="upper right", framealpha=0.95)
fig_curves.tight_layout()
fig_curves.savefig(f"{FIGS}/fig_d8_costs.png", dpi=150, bbox_inches="tight")
plt.close(fig_curves)

finals = [cost8[-1]] + [R["step9"][str(s)]["final_cost"] for s in range(5)]
R["step9_all_equal"] = bool(np.ptp(finals) < 1e-6)
R["step9_spread"] = float(np.ptp(finals))
R["step9_best"] = float(min(finals))
R["step9_worst"] = float(max(finals))
log(f"final costs across the six runs: "
    f"{[round(v, 3) for v in finals]}")
log(f"all equal: {R['step9_all_equal']}; spread {R['step9_spread']:.4f}")


# ===========================================================================
# Step 10 and D11, D12: order estimation
# ===========================================================================

log("\n--- D11 and D12: order estimation by merging ---")
search = estimate_order(Y, MAX_ORDER, Y[:MAX_ORDER], N_ITERS)
R["order"] = {str(m): {"mdl": search["orders"][m]["mdl"],
                       "log_likelihood": search["orders"][m]["log_likelihood"],
                       "L": num_parameters(m, p),
                       "penalty": mdl_penalty(N, m, p)}
              for m in sorted(search["orders"])}
R["order_best"] = int(search["best"])
R["order_trace"] = [[int(c), float(v), k] for c, v, k in search["trace"]]
for m in sorted(search["orders"], reverse=True):
    o = search["orders"][m]
    log(f"M={m}: MDL {o['mdl']:10.4f}   cost {-o['log_likelihood']:10.4f}   "
        f"L(M)={num_parameters(m, p):3d}   "
        f"penalty {mdl_penalty(N, m, p):8.4f}")
log(f"M_hat = {search['best']} (true M = 3)")

m3 = search["orders"][3]
R["order_m3_cost"] = float(-m3["log_likelihood"])
log(f"the merge search's M=3 cost: {R['order_m3_cost']:.4f}; "
    f"best random start {min(finals):.4f}; Step 8 {cost8[-1]:.4f}")

trace = search["trace"]
fig, ax = plt.subplots(figsize=(8.6, 4.4))
em_x = [c for c, v, k in trace if k == "em"]
em_y = [v for c, v, k in trace if k == "em"]
mg_x = [c for c, v, k in trace if k == "merge"]
mg_y = [v for c, v, k in trace if k == "merge"]
ax.plot(em_x, em_y, "-", lw=1.4, color="tab:blue", label="after an EM iteration")
ax.plot(mg_x, mg_y, "v", ms=7, color="crimson", label="immediately after a merge")
for cx in mg_x:
    ax.axvline(cx, color="crimson", lw=0.6, alpha=0.35)
for m in sorted(search["orders"], reverse=True):
    start = (MAX_ORDER - m) * N_ITERS + 1
    ax.annotate(f"$M={m}$", xy=(start + N_ITERS / 2, ax.get_ylim()[1]),
                xytext=(0, -12), textcoords="offset points",
                ha="center", fontsize=7.5, color="gray")
ax.set_xlabel("cumulative EM iteration")
ax.set_ylabel("MDL")
ax.set_title("D11: MDL over the whole merge search, merges marked",
             fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d11_trace.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ms = sorted(search["orders"])
vals = [search["orders"][m]["mdl"] for m in ms]
ax.plot(ms, vals, "o-", lw=1.7, ms=6)
best = search["best"]
ax.plot([best], [search["orders"][best]["mdl"]], "o", ms=13, mfc="none",
        mec="crimson", mew=2.2)
ax.annotate(rf"$\hat M = {best}$",
            xy=(best, search["orders"][best]["mdl"]),
            xytext=(12, 16), textcoords="offset points", color="crimson",
            fontsize=11)
ax.set_xlabel("$M$")
ax.set_ylabel("MDL$(M)$")
ax.set_xticks(ms)
ax.set_title("D12: MDL against the number of components", fontsize=10)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig_d12_mdl.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------------------

with open("results.txt", "w") as f:
    f.write("\n".join(log_lines) + "\n")
with open("results.json", "w") as f:
    json.dump(R, f, indent=2)
log("\nwrote results.txt, results.json, and figures/")
