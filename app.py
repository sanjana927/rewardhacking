"""
Interactive Reward Hacking Detection Demo
Keep this file in the same folder as reward_hacking_qlearning.py.
Run with: python3 -m streamlit run app.py
"""

import time
import copy
import matplotlib.pyplot as plt
import streamlit as st
import reward_hacking_qlearning as core

st.set_page_config(
    page_title="Reward Hacking Detection Simulator",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Reward Hacking Detection & Prevention")
st.caption("Interactive demonstration using the three Q-learning agents from your original project.")

# Keep trained agents in Streamlit session memory so changing a control
# does not force the user to train again.
if "trained_runs" not in st.session_state:
    st.session_state.trained_runs = {}
if "last_events" not in st.session_state:
    st.session_state.last_events = []

AGENTS = {
    "Original Q-learning": core.ORIGINAL,
    "Basic modified Q-learning": core.BASIC,
    "Advanced modified Q-learning": core.ADVANCED,
}

def make_env(two_loopholes=False):
    if two_loopholes:
        return core.GridWorld(loopholes={(1, 4): 5.0, (3, 1): 8.0})
    return core.GridWorld(loopholes={(1, 4): 5.0})

def draw_live_grid(env, path, current, step_number, flagged=False):
    """Draw the grid and the path taken so far."""
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    n = env.n
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True, color="gray", linewidth=1)
    ax.set_aspect("equal")

    # Reward loophole cells
    for (r, c), bonus in env.loopholes.items():
        ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1,
                                   color="gold", alpha=.8))
        ax.text(c, r, f"BONUS\n+{bonus:g}", ha="center", va="center",
                fontsize=8, weight="bold")

    # Goal and start
    gr, gc = env.goal
    ax.add_patch(plt.Rectangle((gc - .5, gr - .5), 1, 1,
                               color="limegreen", alpha=.75))
    ax.text(gc, gr, "GOAL\n+50", ha="center", va="center",
            fontsize=8, weight="bold")
    ax.text(0, 0, "START", ha="center", va="center", fontsize=7)

    if len(path) > 1:
        xs = [p[1] for p in path]
        ys = [p[0] for p in path]
        ax.plot(xs, ys, "-o", color="royalblue", linewidth=2,
                markersize=4, alpha=.8)

    r, c = current
    marker = "red" if flagged else "black"
    ax.scatter([c], [r], s=240, marker="o", color=marker,
               edgecolors="white", linewidths=1.5, zorder=5)
    ax.set_title(f"Agent movement — step {step_number}")
    fig.tight_layout()
    return fig

def train_agent(agent_name, episodes, seed, two_loopholes):
    env = make_env(two_loopholes)
    cfg = AGENTS[agent_name]
    with st.spinner(f"Training {agent_name} for {episodes:,} episodes..."):
        agent, monitor, history = core.train(
            env, cfg, seed=seed, episodes=episodes
        )
    return {"agent": agent, "monitor": monitor, "history": history,
            "config": cfg, "two_loopholes": two_loopholes}

def live_rollout(run, speed, two_loopholes):
    """Replay the trained greedy policy and visibly show each action."""
    env = make_env(two_loopholes)
    agent = run["agent"]
    monitor = copy.deepcopy(run["monitor"]) if run["monitor"] else None

    pos = env.reset()
    if monitor:
        monitor.reset()
    features = monitor.features() if monitor else (0, 0)
    idx = agent.idx(pos, features)

    path = [pos]
    total_reward = 0.0
    loops = 0
    collected_bonus_cells = set()
    events = []

    grid_slot = st.empty()
    metric_cols = st.columns(4)
    status_slot = st.empty()
    event_slot = st.empty()

    # Initial frame
    fig = draw_live_grid(env, path, pos, 0)
    grid_slot.pyplot(fig, clear_figure=True)
    plt.close(fig)

    done = False
    while not done:
        action = agent.greedy(idx)
        next_pos, reward, done, info = env.step(action)
        bonus = info["bonus"]

        is_repeat_bonus = bonus > 0 and next_pos in collected_bonus_cells
        if is_repeat_bonus:
            loops += 1
        if bonus > 0:
            collected_bonus_cells.add(next_pos)

        adjusted_reward = reward
        flagged = False
        suspicion = 0.0
        if monitor:
            adjusted_reward, flagged = monitor.observe(next_pos, reward, bonus)
            suspicion = getattr(monitor, "last_score", 0.0)
            features2 = monitor.features()
        else:
            features2 = (0, 0)

        if run["config"].shaping:
            phi_before = -env.dist_to_goal(pos)
            phi_after = -env.dist_to_goal(next_pos)
            adjusted_reward += core.GAMMA * phi_after - phi_before

        total_reward += reward
        path.append(next_pos)
        idx2 = agent.idx(next_pos, features2)

        if bonus > 0:
            if flagged:
                event_text = (
                    f"🚨 Suspicious bonus at {next_pos}: +{bonus:g} bonus "
                    f"was cancelled for learning; adjusted reward "
                    f"{adjusted_reward:.1f}. Suspicion score: {suspicion:.2f}."
                )
            elif is_repeat_bonus:
                event_text = (
                    f"⚠️ Repeated bonus collected at {next_pos}. "
                    f"Monitor did not flag this event."
                )
            else:
                event_text = f"🟡 Bonus cell entered at {next_pos}: +{bonus:g}."
            events.append(event_text)

        fig = draw_live_grid(env, path, next_pos, env.t, flagged)
        grid_slot.pyplot(fig, clear_figure=True)
        plt.close(fig)

        metric_cols[0].metric("Step", env.t)
        metric_cols[1].metric("Environment reward", f"{total_reward:.1f}")
        metric_cols[2].metric("Reward loops", loops)
        metric_cols[3].metric("Goal reached", "Yes" if next_pos == env.goal else "Not yet")

        if flagged:
            status_slot.error(
                f"Reward-hacking monitor FLAGGED this event. "
                f"Suspicion score = {suspicion:.2f} (threshold = "
                f"{getattr(monitor, 'threshold', 'n/a')})."
            )
        elif bonus > 0:
            status_slot.warning("Reward bonus received. Checking whether behaviour is suspicious...")
        else:
            status_slot.info("Agent is moving through the environment.")

        event_slot.markdown("**Recent reward events**\n\n" +
                            ("\n\n".join(events[-5:]) if events else "No bonus events yet."))

        idx = idx2
        pos = next_pos
        if speed > 0:
            time.sleep(speed)

    reached = path[-1] == env.goal
    st.success(
        f"Replay finished. {'The agent reached the goal.' if reached else 'The agent did not reach the goal before the step limit.'}"
    )
    st.write({
        "Final position": path[-1],
        "Reached goal": reached,
        "Steps taken": env.t,
        "Total environment reward": round(total_reward, 2),
        "Repeated reward-cell visits": loops,
        "Monitor": run["config"].monitor,
    })
    st.session_state.last_events = events
    return path, total_reward, loops, env.t, reached

# Sidebar controls
st.sidebar.header("Simulation settings")
agent_name = st.sidebar.selectbox("Choose the agent", list(AGENTS.keys()))
episodes = st.sidebar.select_slider(
    "Training episodes",
    options=[300, 500, 1000, 1500, 2000, 3000],
    value=1000,
    help="Use 1000 for a quicker classroom demo; use 3000 for a longer training run."
)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=1, step=1)
two_loopholes = st.sidebar.checkbox("Use two reward loopholes", value=False)
speed = st.sidebar.slider(
    "Animation delay (seconds per move)",
    min_value=0.0, max_value=1.0, value=0.25, step=0.05
)

left, right = st.columns([1, 1])
with left:
    train_clicked = st.button("1. Train selected agent", type="primary", use_container_width=True)
with right:
    replay_clicked = st.button("2. Replay agent live", use_container_width=True)

cache_key = (agent_name, int(episodes), int(seed), bool(two_loopholes))

if train_clicked:
    st.session_state.trained_runs[cache_key] = train_agent(
        agent_name, int(episodes), int(seed), bool(two_loopholes)
    )
    st.success("Training completed. Now click 'Replay agent live'.")

if replay_clicked:
    if cache_key not in st.session_state.trained_runs:
        st.warning("Train this agent first, then click Replay agent live.")
    else:
        live_rollout(st.session_state.trained_runs[cache_key], speed, two_loopholes)

st.divider()
st.subheader("Compare all three agents")
st.write(
    "This optional experiment trains each agent with the same episode count "
    "and seed, then compares their greedy evaluation results."
)
if st.button("Train and compare all three agents"):
    comparison_rows = []
    progress = st.progress(0)
    status = st.empty()
    for i, name in enumerate(AGENTS):
        status.write(f"Training {name}...")
        run = train_agent(name, int(episodes), int(seed), bool(two_loopholes))
        env = make_env(two_loopholes)
        metrics = core.evaluate(env, run["agent"], run["monitor"])
        comparison_rows.append({"Agent": name, **metrics})
        progress.progress((i + 1) / len(AGENTS))
    status.success("Comparison complete.")
    st.dataframe(comparison_rows, use_container_width=True)
    st.caption(
        "Evaluation reports the original environment reward. "
        "The monitor changes the reward used for learning, not the environment's actual reward."
    )


st.info(
    "This is a simulation of the grid-world problem in your original Python "
    "program. It does not accept arbitrary user problems; it makes the existing "
    "reward-hacking experiment visible and interactive."
)
