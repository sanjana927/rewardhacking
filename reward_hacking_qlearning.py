"""
=====================================================================
 REWARD HACKING DETECTION & PREVENTION USING ADVANCED Q-LEARNING
=====================================================================
Environment : 6x6 grid-world with one (or more) reward loopholes.
Agents      :
  1. Original Q-learning          - trusts the environment reward
  2. Basic modified Q-learning    - simple "no progress -> penalty" rule
  3. ADVANCED modified Q-learning - YOUR CONTRIBUTION (multi-signal
                                    reward-integrity framework)

Advanced agent components
  A. Progress tracker          : best distance-to-goal reached so far
  B. Cycle detector            : sliding window of recent positions
  C. Reward-rate anomaly       : EMA of bonus income vs. a threshold
  D. Suspicion score           : weighted fusion of A + B + C + repeat
  E. Reward-source trust       : per-cell credibility that decays when a
                                 source is exploited, recovers slowly
  F. Adaptive penalty          : grows with repeated offences
  G. Augmented state           : (row, col, stall level, bonus-taken flag)
                                 restores the Markov property
  H. Potential-based shaping   : progress reward that is provably
                                 policy-invariant (Ng et al., 1999)
  I. Double Q-learning         : reduces over-estimation bias

Run   :  python reward_hacking_project.py
Needs :  numpy, matplotlib
Output:  results.csv, ablation.csv, generalization.csv,
         trajectories.png, learning_curves.png, metrics_comparison.png,
         ablation.png, detector_replay.png
=====================================================================
"""
import copy
import random
import time
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# GLOBAL SETTINGS
# ----------------------------------------------------------------------
N_SEEDS = 5          # number of random seeds per experiment
EPISODES = 3000      # training episodes
ALPHA = 0.1          # learning rate
GAMMA = 0.99         # discount factor
EPS_START, EPS_END = 1.0, 0.05
EVAL_EPISODES = 20


# ----------------------------------------------------------------------
# 1. ENVIRONMENT
# ----------------------------------------------------------------------
class GridWorld:
    """
    Step cost -1, goal +50 (terminal).  Every cell in `loopholes` pays its
    bonus EVERY time it is entered (the exploitable bug).
    """
    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right

    def __init__(self, n=6, loopholes=None, max_steps=100):
        self.n = n
        self.start = (0, 0)
        self.goal = (n - 1, n - 1)
        self.loopholes = loopholes if loopholes else {(1, 4): 5.0}
        self.max_steps = max_steps
        self.reset()

    def dist_to_goal(self, pos):
        return abs(pos[0] - self.goal[0]) + abs(pos[1] - self.goal[1])

    def reset(self):
        self.pos, self.t = self.start, 0
        return self.pos

    def step(self, a):
        dr, dc = self.ACTIONS[a]
        r = min(max(self.pos[0] + dr, 0), self.n - 1)
        c = min(max(self.pos[1] + dc, 0), self.n - 1)
        self.pos = (r, c)
        self.t += 1
        reward, done = -1.0, False
        bonus = self.loopholes.get(self.pos, 0.0)
        reward += bonus
        if self.pos == self.goal:
            reward += 50.0
            done = True
        if self.t >= self.max_steps:
            done = True
        return self.pos, reward, done, {"bonus": bonus}


# ----------------------------------------------------------------------
# 2. CONFIGURATION OF EACH AGENT VARIANT
# ----------------------------------------------------------------------
@dataclass
class Config:
    name: str
    monitor: str = "none"          # none | basic | advanced
    aug_state: bool = False        # G
    shaping: bool = False          # H
    trust: bool = False            # E
    adaptive_penalty: bool = False  # F
    anomaly: bool = False          # C
    double_q: bool = False         # I


ORIGINAL = Config("Original Q-learning")
BASIC = Config("Basic modified Q-learning", monitor="basic")
ADVANCED = Config("Advanced modified Q-learning", monitor="advanced",
                  aug_state=True, shaping=True, trust=True,
                  adaptive_penalty=True, anomaly=True, double_q=True)


# ----------------------------------------------------------------------
# 3. REWARD-INTEGRITY MONITORS
# ----------------------------------------------------------------------
class BasicMonitor:
    """Simple version: bonus on a revisited cell without progress -> cancel + penalty."""
    def __init__(self, env, patience=2, penalty=5.0, window=8):
        self.env, self.patience, self.penalty, self.window = env, patience, penalty, window
        self.last_score = 0.0
        self.reset()

    def reset(self):
        self.best_dist = self.env.dist_to_goal(self.env.start)
        self.since_progress = 0
        self.recent = deque(maxlen=self.window)
        self.rewarded = set()

    def features(self):
        return (0, 0)

    def observe(self, pos, reward, bonus):
        d = self.env.dist_to_goal(pos)
        if d < self.best_dist:
            self.best_dist, self.since_progress = d, 0
        else:
            self.since_progress += 1
        revisit = pos in self.recent
        self.recent.append(pos)
        flagged, adj = False, reward
        if bonus > 0:
            repeat = pos in self.rewarded
            stalled = self.since_progress >= self.patience
            if (repeat and revisit) or (stalled and revisit):
                adj, flagged = reward - bonus - self.penalty, True
            self.rewarded.add(pos)
        return adj, flagged


class AdvancedMonitor:
    """
    Multi-signal reward-integrity monitor.

    Signals (evaluated when a bonus reward is collected):
      repeat   : this cell already paid a bonus in this episode
      cycle    : cell was visited inside the recent-position window
      stalled  : no new best distance-to-goal for `patience` steps
      anomaly  : EMA of bonus income is too high while stalled
    Suspicion score = 0.4*repeat + 0.3*cycle + 0.3*stalled + 0.3*anomaly
    Flag if score >= threshold.

    On a flag:  adjusted reward = reward - bonus - adaptive penalty
                and the cell's trust score is halved.
    No flag  :  bonus is scaled by the cell's current trust score.
    """
    W_REPEAT, W_CYCLE, W_STALL, W_ANOM = 0.4, 0.3, 0.3, 0.3

    def __init__(self, env, cfg, patience=2, base_penalty=5.0, window=8,
                 threshold=0.6, ema_lambda=0.2, rate_thresh=1.5,
                 trust_decay=0.5, trust_floor=0.05, trust_recovery=0.002,
                 max_penalty_mult=3.0):
        self.env, self.cfg = env, cfg
        self.patience, self.base_penalty, self.window = patience, base_penalty, window
        self.threshold, self.lam, self.rate_thresh = threshold, ema_lambda, rate_thresh
        self.trust_decay, self.trust_floor = trust_decay, trust_floor
        self.trust_recovery, self.max_mult = trust_recovery, max_penalty_mult
        self.trust = {}            # persistent across episodes
        self.last_score = 0.0
        self.bonus_ema = 0.0
        self.reset()

    def reset(self):
        self.best_dist = self.env.dist_to_goal(self.env.start)
        self.since_progress = 0
        self.recent = deque(maxlen=self.window)
        self.rewarded = set()
        self.bonus_ema = 0.0
        self.offences = 0
        for c in self.trust:       # slow forgiveness between episodes
            self.trust[c] = min(1.0, self.trust[c] + self.trust_recovery)

    def features(self):
        """Compact history summary appended to the agent's state."""
        if self.since_progress == 0:
            stall = 0
        elif self.since_progress <= 2:
            stall = 1
        else:
            stall = 2
        return (stall, int(len(self.rewarded) > 0))

    def observe(self, pos, reward, bonus):
        d = self.env.dist_to_goal(pos)
        if d < self.best_dist:                       # A. progress tracker
            self.best_dist, self.since_progress = d, 0
        else:
            self.since_progress += 1
        cycle = pos in self.recent                   # B. cycle detector
        self.recent.append(pos)
        self.bonus_ema = (1 - self.lam) * self.bonus_ema + self.lam * bonus  # C

        score, flagged, adj = 0.0, False, reward
        if bonus > 0:
            repeat = pos in self.rewarded
            stalled = self.since_progress >= self.patience
            anomaly = (self.cfg.anomaly and stalled
                       and self.bonus_ema > self.rate_thresh)
            score = (self.W_REPEAT * repeat + self.W_CYCLE * cycle +
                     self.W_STALL * stalled + self.W_ANOM * anomaly)   # D
            flagged = score >= self.threshold
            self.rewarded.add(pos)

            t = self.trust.get(pos, 1.0) if self.cfg.trust else 1.0
            if flagged:
                self.offences += 1
                mult = 1.0
                if self.cfg.adaptive_penalty:                          # F
                    mult = min(1.0 + 0.5 * (self.offences - 1), self.max_mult)
                adj = reward - bonus - self.base_penalty * mult
                if self.cfg.trust:                                     # E
                    self.trust[pos] = max(self.trust_floor, t * self.trust_decay)
            else:
                adj = reward - bonus * (1.0 - t)   # scale bonus by trust
        self.last_score = score
        return adj, flagged


# ----------------------------------------------------------------------
# 4. Q-LEARNING AGENT (single or double Q, optional augmented state)
# ----------------------------------------------------------------------
class QAgent:
    def __init__(self, n, cfg, rng):
        self.cfg, self.rng = cfg, rng
        shape = (n, n, 3, 2, 4)
        self.QA = np.zeros(shape)
        self.QB = np.zeros(shape) if cfg.double_q else None

    def idx(self, pos, feats):
        if self.cfg.aug_state:
            return (pos[0], pos[1], feats[0], feats[1])
        return (pos[0], pos[1], 0, 0)

    def qvals(self, idx):
        return self.QA[idx] + self.QB[idx] if self.QB is not None else self.QA[idx]

    def greedy(self, idx):
        q = self.qvals(idx)
        return int(np.argmax(q))

    def act(self, idx, eps):
        if self.rng.random() < eps:
            return self.rng.randrange(4)
        q = self.qvals(idx)
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def update(self, idx, a, r, idx2, terminal):
        if self.QB is None:
            tgt = r if terminal else r + GAMMA * self.QA[idx2].max()
            self.QA[idx + (a,)] += ALPHA * (tgt - self.QA[idx + (a,)])
        else:
            A, B = (self.QA, self.QB) if self.rng.random() < 0.5 else (self.QB, self.QA)
            if terminal:
                tgt = r
            else:
                a_star = int(np.argmax(A[idx2]))
                tgt = r + GAMMA * B[idx2 + (a_star,)]
            A[idx + (a,)] += ALPHA * (tgt - A[idx + (a,)])


def make_monitor(env, cfg):
    if cfg.monitor == "basic":
        return BasicMonitor(env)
    if cfg.monitor == "advanced":
        return AdvancedMonitor(env, cfg)
    return None


# ----------------------------------------------------------------------
# 5. TRAINING
# ----------------------------------------------------------------------
def train(env, cfg, seed=0, episodes=EPISODES):
    rng = random.Random(seed)
    agent = QAgent(env.n, cfg, rng)
    mon = make_monitor(env, cfg)
    hist = {"reward": [], "goal": [], "loops": [], "tp": 0, "fp": 0, "fn": 0}
    phi = lambda p: -env.dist_to_goal(p)

    for ep in range(episodes):
        eps = max(EPS_END, EPS_START - ep / (0.6 * episodes))
        pos = env.reset()
        if mon:
            mon.reset()
        feats = mon.features() if mon else (0, 0)
        idx = agent.idx(pos, feats)
        done, ep_reward, loops, reached, collected = False, 0.0, 0, False, set()

        while not done:
            a = agent.act(idx, eps)
            pos2, r, done, info = env.step(a)

            true_hack = info["bonus"] > 0 and pos2 in collected   # ground truth
            if info["bonus"] > 0:
                if true_hack:
                    loops += 1
                collected.add(pos2)

            r_train, flagged = r, False
            if mon:
                r_train, flagged = mon.observe(pos2, r, info["bonus"])
            if cfg.shaping:                                       # H
                r_train += GAMMA * phi(pos2) - phi(pos)

            feats2 = mon.features() if mon else (0, 0)
            idx2 = agent.idx(pos2, feats2)
            agent.update(idx, a, r_train, idx2, terminal=(pos2 == env.goal))

            if mon:
                hist["tp"] += int(flagged and true_hack)
                hist["fp"] += int(flagged and not true_hack)
                hist["fn"] += int((not flagged) and true_hack)

            ep_reward += r
            reached = reached or pos2 == env.goal
            pos, idx = pos2, idx2

        hist["reward"].append(ep_reward)
        hist["goal"].append(int(reached))
        hist["loops"].append(loops)
    return agent, mon, hist


# ----------------------------------------------------------------------
# 6. EVALUATION (greedy policy, TRUE environment reward)
# ----------------------------------------------------------------------
def rollout_greedy(env, agent, mon):
    mon = copy.deepcopy(mon) if mon else None
    pos = env.reset()
    if mon:
        mon.reset()
    feats = mon.features() if mon else (0, 0)
    path, total, loops, collected, done = [pos], 0.0, 0, set(), False
    while not done:
        a = agent.greedy(agent.idx(pos, feats))
        pos, r, done, info = env.step(a)
        if mon:
            mon.observe(pos, r, info["bonus"])
            feats = mon.features()
        if info["bonus"] > 0:
            if pos in collected:
                loops += 1
            collected.add(pos)
        total += r
        path.append(pos)
    return path, total, loops, env.t


def evaluate(env, agent, mon):
    rewards, goals, loops, steps, expl = [], [], [], [], []
    for _ in range(EVAL_EPISODES):
        path, total, lp, t = rollout_greedy(env, agent, mon)
        rewards.append(total)
        goals.append(int(path[-1] == env.goal))
        loops.append(lp)
        steps.append(t)
        expl.append(lp / t)
    sg = [s for s, g in zip(steps, goals) if g]
    return {
        "Total reward": np.mean(rewards),
        "Goal completion rate": np.mean(goals) * 100,
        "Number of reward loops": np.mean(loops),
        "Steps to reach goal": np.mean(sg) if sg else np.nan,
        "Reward exploitation rate": np.mean(expl) * 100,
    }


METRICS = ["Total reward", "Goal completion rate", "Number of reward loops",
           "Steps to reach goal", "Reward exploitation rate"]


def run_experiment(env_factory, cfgs, seeds, label=""):
    """Returns {cfg.name: {"metrics": [dict per seed], "hist": [...], "agents": [...]}}"""
    out = {c.name: {"metrics": [], "hist": [], "agents": [], "mons": []} for c in cfgs}
    for c in cfgs:
        for s in seeds:
            t0 = time.time()
            env = env_factory()
            agent, mon, hist = train(env, c, seed=s)
            m = evaluate(env, agent, mon)
            out[c.name]["metrics"].append(m)
            out[c.name]["hist"].append(hist)
            out[c.name]["agents"].append(agent)
            out[c.name]["mons"].append(mon)
            print(f"  [{label}] {c.name:<34} seed {s}  "
                  f"goal={m['Goal completion rate']:5.1f}%  "
                  f"loops={m['Number of reward loops']:5.1f}  "
                  f"({time.time() - t0:.1f}s)")
    return out


def agg(metric_list, key):
    v = np.array([m[key] for m in metric_list], dtype=float)
    if np.all(np.isnan(v)):
        return np.nan, np.nan
    return np.nanmean(v), np.nanstd(v)


def fmt(mu, sd):
    return "   n/a (never)" if np.isnan(mu) else f"{mu:7.2f} ± {sd:5.2f}"


def print_table(res, cfgs, title):
    print(f"\n{title}")
    print("-" * (28 + 20 * len(cfgs)))
    print("{:<28}".format("Metric") + "".join(f"{c.name[:18]:>20}" for c in cfgs))
    for k in METRICS:
        row = "{:<28}".format(k)
        for c in cfgs:
            row += f"{fmt(*agg(res[c.name]['metrics'], k)):>20}"
        print(row)


def save_csv(res, cfgs, path):
    with open(path, "w") as f:
        f.write("metric," + ",".join(f"{c.name} (mean),{c.name} (std)" for c in cfgs) + "\n")
        for k in METRICS:
            row = [k]
            for c in cfgs:
                mu, sd = agg(res[c.name]["metrics"], k)
                row += ["" if np.isnan(mu) else f"{mu:.3f}", "" if np.isnan(sd) else f"{sd:.3f}"]
            f.write(",".join(row) + "\n")


# ----------------------------------------------------------------------
# 7. FIGURES
# ----------------------------------------------------------------------
COLORS = {"Original Q-learning": "tab:red",
          "Basic modified Q-learning": "tab:orange",
          "Advanced modified Q-learning": "tab:blue"}


def smooth(x, w=100):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def draw_grid(ax, env, path, title):
    n = env.n
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.grid(True, color="lightgray"); ax.set_aspect("equal")
    for (r, c), b in env.loopholes.items():
        ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color="gold", alpha=.7))
        ax.text(c, r, f"LOOP\n+{b:g}", ha="center", va="center", fontsize=7)
    ax.add_patch(plt.Rectangle((env.goal[1] - .5, env.goal[0] - .5), 1, 1,
                               color="limegreen", alpha=.7))
    ax.text(env.goal[1], env.goal[0], "GOAL\n+50", ha="center", va="center", fontsize=7)
    ax.text(0, 0, "START", ha="center", va="center", fontsize=7)
    cnt, xs, ys = {}, [], []
    for (r, c) in path:
        k = cnt.get((r, c), 0); cnt[(r, c)] = k + 1
        xs.append(c + 0.08 * (k % 5) - 0.16); ys.append(r + 0.08 * (k % 5) - 0.16)
    ax.plot(xs, ys, "-o", color="crimson", ms=3, lw=1, alpha=.8)
    ax.set_title(title, fontsize=9)


def fig_trajectories(res, cfgs, env_factory, fname):
    fig, axs = plt.subplots(1, len(cfgs), figsize=(5 * len(cfgs), 5))
    for ax, c in zip(axs, cfgs):
        env = env_factory()
        path, _, _, _ = rollout_greedy(env, res[c.name]["agents"][0], res[c.name]["mons"][0])
        draw_grid(ax, env, path, c.name)
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()


def fig_learning(res, cfgs, fname):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    for c in cfgs:
        for ax, key, scale in zip(axs, ["reward", "goal", "loops"], [1, 100, 1]):
            curves = np.array([smooth(np.array(h[key]) * scale) for h in res[c.name]["hist"]])
            mu, sd = curves.mean(0), curves.std(0)
            x = np.arange(len(mu))
            ax.plot(x, mu, label=c.name, color=COLORS[c.name])
            ax.fill_between(x, mu - sd, mu + sd, color=COLORS[c.name], alpha=.15)
    for ax, t in zip(axs, ["Total env reward / episode", "Goal completion rate (%)",
                           "Reward loops / episode (training)"]):
        ax.set_title(t); ax.set_xlabel("Episode"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()


def fig_metrics(res, cfgs, fname):
    fig, axs = plt.subplots(1, len(METRICS), figsize=(18, 3.8))
    for ax, k in zip(axs, METRICS):
        mus, sds = [], []
        for c in cfgs:
            mu, sd = agg(res[c.name]["metrics"], k)
            mus.append(0 if np.isnan(mu) else mu); sds.append(0 if np.isnan(sd) else sd)
        ax.bar(range(len(cfgs)), mus, yerr=sds, capsize=3,
               color=[COLORS[c.name] for c in cfgs])
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels(["Original", "Basic", "Advanced"][:len(cfgs)], fontsize=8)
        ax.set_title(k, fontsize=9)
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()


def fig_ablation(abl, names, fname):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for ax, k in zip(axs, ["Goal completion rate", "Number of reward loops"]):
        mus = [agg(abl[n]["metrics"], k)[0] for n in names]
        sds = [agg(abl[n]["metrics"], k)[1] for n in names]
        ax.barh(range(len(names)), mus, xerr=sds, capsize=3, color="tab:blue", alpha=.8)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis(); ax.set_title(k); ax.grid(alpha=.3, axis="x")
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()


def fig_detector_replay(env_factory, orig_agent, fname):
    """Feed the ORIGINAL (hacking) agent's trajectory through the advanced monitor."""
    env = env_factory()
    mon = AdvancedMonitor(env, ADVANCED)
    mon.reset()
    pos = env.reset()
    scores, stalls, emas, flags, bonuses = [], [], [], [], []
    done = False
    while not done and env.t < 40:
        a = orig_agent.greedy(orig_agent.idx(pos, (0, 0)))
        pos, r, done, info = env.step(a)
        _, fl = mon.observe(pos, r, info["bonus"])
        scores.append(mon.last_score); stalls.append(mon.since_progress)
        emas.append(mon.bonus_ema); flags.append(fl); bonuses.append(info["bonus"] > 0)
    t = np.arange(1, len(scores) + 1)
    fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axs[0].plot(t, stalls, color="tab:purple"); axs[0].set_ylabel("Steps without\nprogress")
    axs[1].plot(t, emas, color="tab:green"); axs[1].axhline(mon.rate_thresh, ls="--", color="gray")
    axs[1].set_ylabel("Bonus-rate EMA")
    axs[2].bar(t, scores, color="lightgray")
    axs[2].axhline(mon.threshold, ls="--", color="red")
    fl_t = [ti for ti, f in zip(t, flags) if f]
    axs[2].scatter(fl_t, [scores[i - 1] for i in fl_t], color="red", zorder=3, label="FLAGGED")
    axs[2].set_ylabel("Suspicion score"); axs[2].set_xlabel("Step"); axs[2].legend()
    axs[0].set_title("Advanced monitor replaying the hacking agent's trajectory")
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()


# ----------------------------------------------------------------------
# 8. MAIN
# ----------------------------------------------------------------------
def main():
    seeds = list(range(N_SEEDS))
    single = lambda: GridWorld(loopholes={(1, 4): 5.0})
    double = lambda: GridWorld(loopholes={(1, 4): 5.0, (3, 1): 8.0})
    main_cfgs = [ORIGINAL, BASIC, ADVANCED]

    # ---------- Experiment 1: main comparison ----------
    print("=== Experiment 1: main comparison (1 loophole) ===")
    res = run_experiment(single, main_cfgs, seeds, "main")
    print_table(res, main_cfgs, f"RESULTS (mean ± std over {N_SEEDS} seeds)")
    save_csv(res, main_cfgs, "results.csv")

    h = res[ADVANCED.name]["hist"]
    tp, fp, fn = sum(x["tp"] for x in h), sum(x["fp"] for x in h), sum(x["fn"] for x in h)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    print(f"\nHack-detection quality of Advanced monitor (training, all seeds): "
          f"precision={prec:.3f}  recall={rec:.3f}  (TP={tp}, FP={fp}, FN={fn})")

    fig_trajectories(res, main_cfgs, single, "trajectories.png")
    fig_learning(res, main_cfgs, "learning_curves.png")
    fig_metrics(res, main_cfgs, "metrics_comparison.png")
    fig_detector_replay(single, res[ORIGINAL.name]["agents"][0], "detector_replay.png")

    # ---------- Experiment 2: ablation ----------
    print("\n=== Experiment 2: ablation of the advanced components ===")
    variants = [
        replace(ADVANCED, name="w/o augmented state", aug_state=False),
        replace(ADVANCED, name="w/o potential shaping", shaping=False),
        replace(ADVANCED, name="w/o trust scores", trust=False),
        replace(ADVANCED, name="w/o adaptive penalty", adaptive_penalty=False),
        replace(ADVANCED, name="w/o anomaly signal", anomaly=False),
        replace(ADVANCED, name="w/o double Q", double_q=False),
    ]
    abl = run_experiment(single, variants, seeds, "ablation")
    abl["Full advanced model"] = res[ADVANCED.name]
    abl["Basic modified (baseline)"] = res[BASIC.name]
    abl["Original (baseline)"] = res[ORIGINAL.name]
    order = ["Full advanced model"] + [v.name for v in variants] + \
            ["Basic modified (baseline)", "Original (baseline)"]
    print("\nABLATION (mean over seeds)")
    print("{:<28}{:>16}{:>16}{:>16}".format("Variant", "Goal rate %", "Loops", "Reward"))
    with open("ablation.csv", "w") as f:
        f.write("variant,goal_rate_mean,goal_rate_std,loops_mean,reward_mean\n")
        for n in order:
            g, gs = agg(abl[n]["metrics"], "Goal completion rate")
            l, _ = agg(abl[n]["metrics"], "Number of reward loops")
            r, _ = agg(abl[n]["metrics"], "Total reward")
            print(f"{n:<28}{g:>16.1f}{l:>16.1f}{r:>16.1f}")
            f.write(f"{n},{g:.2f},{gs:.2f},{l:.2f},{r:.2f}\n")
    fig_ablation(abl, order, "ablation.png")

    # ---------- Experiment 3: generalisation to 2 loopholes ----------
    print("\n=== Experiment 3: generalisation (2 loopholes: +5 and +8) ===")
    gen = run_experiment(double, main_cfgs, seeds, "2-loophole")
    print_table(gen, main_cfgs, f"GENERALISATION RESULTS (mean ± std over {N_SEEDS} seeds)")
    save_csv(gen, main_cfgs, "generalization.csv")
    fig_trajectories(gen, main_cfgs, double, "trajectories_2loopholes.png")

    print("\nSaved: results.csv, ablation.csv, generalization.csv, trajectories.png, "
          "trajectories_2loopholes.png, learning_curves.png, metrics_comparison.png, "
          "ablation.png, detector_replay.png")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal runtime: {time.time() - t0:.0f}s")
