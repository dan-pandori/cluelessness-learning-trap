"""
Toy simulations for 'The Learning Trap' essay (Cluelessness Critiques Competition).

Three models:
  1. Feedback-rich bandit with imprecise priors: does maximality + status-quo
     default create a self-perpetuating incomparability trap?
  2. Feedback-free one-shot choice: the concession case, where precisification
     buys nothing.
  3. Action-triggered awareness growth: value of information from "guessing",
     and whether act-then-adapt POLICIES are robustly better than abstention
     even under the imprecise agent's own (maximality) standards.

All models are deliberately minimal. Reproducible via fixed seeds.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng_global = np.random.default_rng(0)

# ----------------------------------------------------------------------------
# MODEL 1: Bandit with imprecise priors
# ----------------------------------------------------------------------------
# K risky "interventions" with unknown true per-step value theta_k ~ N(0, 1).
# One "safe" option with known value 0 (staying home / following common-sense
# norms only). Noisy feedback: pulling arm k yields theta_k + N(0, sigma^2).
#
# Agents:
#   A. Precise Bayesian (Thompson sampling), prior N(0,1) on each arm.
#   B. Imprecise + status-quo default: credal set of priors N(m,1),
#      m in [-w, +w]. Acts on an arm only if that arm ROBUSTLY beats the safe
#      option (its worst-case posterior mean > 0); if several, picks the one
#      with best worst-case mean; else takes safe option.
#   C. Imprecise + liberal picking: computes the maximal (undominated) set
#      under the same credal set, treats all maximal options as permissible,
#      and picks uniformly at random among them (safe option included as a
#      candidate).
#   D. Uniform random over risky arms (baseline).
#
# The point: B and C share identical *epistemic* states. They differ only in
# what fills the action-guidance vacuum that incomparability creates.

def model1(K=10, T=500, R=300, sigma=2.0, w=1.5, n_prior_grid=7, seed=1):
    rng = np.random.default_rng(seed)
    prior_means = np.linspace(-w, w, n_prior_grid)
    prior_var = 1.0
    results = {name: np.zeros((R, T)) for name in ["precise", "imprec_default", "imprec_liberal", "random"]}
    acted_frac = np.zeros((R, T))  # whether imprec_default acted (vs safe) each step

    for r in range(R):
        theta = rng.normal(0, 1, K)

        # --- Agent A: Thompson sampling ---
        n = np.zeros(K); s = np.zeros(K)  # counts, sums
        vals = np.zeros(T)
        for t in range(T):
            post_var = 1.0 / (1.0 / prior_var + n / sigma**2)
            post_mean = post_var * (0.0 / prior_var + s / sigma**2)
            draw = rng.normal(post_mean, np.sqrt(post_var))
            # safe option has known value 0; Thompson: sample and compare to 0
            k = int(np.argmax(draw))
            if draw[k] > 0:
                x = theta[k] + rng.normal(0, sigma)
                n[k] += 1; s[k] += x
                vals[t] = theta[k]
            else:
                vals[t] = 0.0
        results["precise"][r] = np.cumsum(vals)

        # --- Agents B and C share posterior-interval machinery ---
        def post_interval(n, s):
            post_var = 1.0 / (1.0 / prior_var + n / sigma**2)
            lo = post_var * (prior_means[0] / prior_var + s / sigma**2)
            hi = post_var * (prior_means[-1] / prior_var + s / sigma**2)
            return lo, hi

        # Agent B: imprecise + status-quo default
        n = np.zeros(K); s = np.zeros(K)
        vals = np.zeros(T)
        for t in range(T):
            lo, hi = post_interval(n, s)
            robust = np.where(lo > 0)[0]
            if len(robust) > 0:
                k = robust[np.argmax(lo[robust])]
                x = theta[k] + rng.normal(0, sigma)
                n[k] += 1; s[k] += x
                vals[t] = theta[k]
                acted_frac[r, t] = 1.0
            else:
                vals[t] = 0.0
        results["imprec_default"][r] = np.cumsum(vals)

        # Agent C: imprecise + liberal picking among maximal set
        n = np.zeros(K); s = np.zeros(K)
        vals = np.zeros(T)
        for t in range(T):
            lo, hi = post_interval(n, s)
            # options: arms 0..K-1 and safe (interval [0,0])
            los = np.append(lo, 0.0); his = np.append(hi, 0.0)
            # option i is dominated if exists j with lo_j > hi_i
            maximal = [i for i in range(K + 1) if not np.any(los > his[i] + 1e-12)]
            choice = maximal[rng.integers(len(maximal))]
            if choice < K:
                x = theta[choice] + rng.normal(0, sigma)
                n[choice] += 1; s[choice] += x
                vals[t] = theta[choice]
            else:
                vals[t] = 0.0
        results["imprec_liberal"][r] = np.cumsum(vals)

        # Agent D: uniform random over risky arms
        ks = rng.integers(0, K, T)
        results["random"][r] = np.cumsum(theta[ks])

    return results, acted_frac


# ----------------------------------------------------------------------------
# MODEL 2: Feedback-free one-shot choice (the concession case)
# ----------------------------------------------------------------------------
# One decision, consequences never observed, driven by an unknown mechanism u
# that is symmetric conditional on everything the agent knows. The "precise"
# agent precisifies by drawing an arbitrary prior mean and acts on it.
# Question: does precisification outperform (i) random choice, (ii) abstention?

def model2(R=200000, seed=2):
    rng = np.random.default_rng(seed)
    # Two actions A, B. True values: v_A = u, v_B = -u, with u ~ N(0,1).
    # Agent's evidence is symmetric in u. Precisifier draws an arbitrary
    # "best guess" g ~ N(0, 0.5) about u (uncorrelated with truth, since there
    # is no evidence to correlate it) and picks argmax of implied EVs.
    u = rng.normal(0, 1, R)
    g = rng.normal(0, 0.5, R)  # arbitrary precisification, uncorrelated with u
    v_precise = np.where(g > 0, u, -u)
    v_random = np.where(rng.random(R) > 0.5, u, -u)
    v_abstain = np.zeros(R)
    return {
        "precise_mean": v_precise.mean(), "precise_se": v_precise.std() / np.sqrt(R),
        "random_mean": v_random.mean(), "random_se": v_random.std() / np.sqrt(R),
        "abstain_mean": 0.0,
        "precise_sd": v_precise.std(), "random_sd": v_random.std(),
    }


# ----------------------------------------------------------------------------
# MODEL 3: Action-triggered awareness growth
# ----------------------------------------------------------------------------
# Two domains. Familiar domain F: known value d=1 per step. Unfamiliar domain
# U: governed by a mechanism the agent is initially unaware of. With prob p
# the mechanism is favourable (value g per step once understood); with prob
# 1-p it is harmful (one-time cost c on first contact). Entering U once
# reveals the mechanism (awareness growth); the agent can then exploit or
# retreat to F.
#
# Policies:
#   EXPLORE: enter U at t=0; if good, stay (g/step); if bad, pay c once,
#            retreat to F (1/step thereafter).
#   ABSTAIN: stay in F forever (total = T).
#
# Analytic totals:
#   V_explore(p) = p * (g*T) + (1-p) * (-c + (T-1)*1)
#   V_abstain    = T
#
# Key question for the imprecise agent: for p in a WIDE interval [p_lo, p_hi],
# is EXPLORE robustly better (worst case over p)? Since V_explore is monotone
# increasing in p (when g*T > T-1-c... generally true for g>1), worst case is
# at p_lo. Threshold p*(T): the p above which EXPLORE beats ABSTAIN:
#   p* = (1 + c) / (g*T - T + 1 + c)   [solving p*g*T + (1-p)(T-1-c) = T]
# p* -> 0 as T grows: horizon shrinks the region of genuine incomparability.

def model3_heatmap(T=100, g=2.0, p_grid=None, c_grid=None):
    if p_grid is None:
        p_grid = np.linspace(0.0, 0.5, 201)
    if c_grid is None:
        c_grid = np.linspace(0.0, 200.0, 201)
    P, C = np.meshgrid(p_grid, c_grid)
    V_explore = P * (g * T) + (1 - P) * (-C + (T - 1) * 1.0)
    V_abstain = T * 1.0
    return p_grid, c_grid, V_explore - V_abstain

def model3_threshold_vs_T(g=2.0, c=50.0, Ts=None):
    if Ts is None:
        Ts = np.arange(5, 501, 5)
    ps = (1.0 + c) / (g * Ts - Ts + 1.0 + c)
    return Ts, np.clip(ps, 0, 1)


# ----------------------------------------------------------------------------
# Run everything, print summary stats, save figures
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

    # ---------------- Model 1 ----------------
    res, acted = model1()
    T = res["precise"].shape[1]
    print("=== MODEL 1 (bandit, K=10, T=500, 300 runs) ===")
    for name in ["precise", "imprec_liberal", "random", "imprec_default"]:
        final = res[name][:, -1]
        print(f"{name:16s} final cumulative value: mean={final.mean():8.1f}  sd={final.std():7.1f}")
    print(f"imprec_default: fraction of steps acted (vs safe): {acted.mean():.4f}")
    print(f"imprec_default: fraction of RUNS that ever acted:  {(acted.sum(axis=1) > 0).mean():.4f}")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels = {
        "precise": "Precise Bayesian (Thompson sampling)",
        "imprec_liberal": "Imprecise, picks freely among maximal set",
        "random": "Uniform random over interventions",
        "imprec_default": "Imprecise, status-quo default when incomparable",
    }
    colors = {"precise": "#1a6faa", "imprec_liberal": "#2e9e57", "random": "#999999", "imprec_default": "#c0392b"}
    t = np.arange(T)
    for name in ["precise", "imprec_liberal", "random", "imprec_default"]:
        m = res[name].mean(axis=0)
        se = res[name].std(axis=0) / np.sqrt(res[name].shape[0])
        ax.plot(t, m, label=labels[name], color=colors[name], lw=1.8)
        ax.fill_between(t, m - 2 * se, m + 2 * se, color=colors[name], alpha=0.15, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Cumulative realized value")
    ax.set_title("Model 1: identical credences, different responses to incomparability")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig("figures/fig1_bandit.png", bbox_inches="tight")

    # ---------------- Model 2 ----------------
    m2 = model2()
    print("\n=== MODEL 2 (one-shot, feedback-free, 200k draws) ===")
    print(f"precisified best guess: mean value = {m2['precise_mean']:+.4f} (se {m2['precise_se']:.4f}), sd {m2['precise_sd']:.3f}")
    print(f"random choice:          mean value = {m2['random_mean']:+.4f} (se {m2['random_se']:.4f}), sd {m2['random_sd']:.3f}")
    print(f"abstain:                mean value = {m2['abstain_mean']:+.4f}, sd 0")

    # ---------------- Model 3 ----------------
    p_grid, c_grid, diff = model3_heatmap()
    Ts, ps = model3_threshold_vs_T()
    print("\n=== MODEL 3 (awareness growth) ===")
    print(f"T=100, g=2, c=50: explore beats abstain iff p > {(1+50)/(2*100-100+1+50):.4f}")
    for Tq in [10, 50, 100, 250, 500]:
        pq = (1 + 50) / (2 * Tq - Tq + 1 + 50)
        print(f"  threshold p* at T={Tq:4d}: {min(pq,1):.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    ax = axes[0]
    im = ax.pcolormesh(p_grid, c_grid, diff, cmap="RdBu", shading="auto",
                       vmin=-np.abs(diff).max(), vmax=np.abs(diff).max())
    cs = ax.contour(p_grid, c_grid, diff, levels=[0], colors="k", linewidths=1.5)
    ax.clabel(cs, fmt={0: "break-even"}, fontsize=8)
    ax.set_xlabel("p  (probability the unknown mechanism is favourable)")
    ax.set_ylabel("c  (one-time harm if unfavourable)")
    ax.set_title("Explore minus Abstain, T=100, g=2")
    fig.colorbar(im, ax=ax, label="Value difference")

    ax = axes[1]
    ax.plot(Ts, ps, color="#1a6faa", lw=2)
    ax.set_xlabel("Horizon T")
    ax.set_ylabel("Threshold p* for Explore > Abstain")
    ax.set_title("Longer horizons shrink the incomparability region\n(g=2, c=50)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/fig2_awareness.png", bbox_inches="tight")

    print("\nFigures saved.")
