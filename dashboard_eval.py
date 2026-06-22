import os
import sys
import time
import torch
import traci
import numpy as np
import matplotlib.pyplot as plt
from agent import DDQNAgent
from state_collector import (
    TrafficObserver,
    TLS_ID,
    STATE_SIZE,
    ACTION_SIZE,
    MAX_STEPS,
    MAX_GREEN_TIME,
    GREEN_STEPS,
)

# 1. ENVIRONMENT CONFIGURATION
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

PHASE_LABELS = ["North (0)", "East (1)", "South (2)", "West (3)"]
GUI_SETTINGS_FILE = "gui.view.xml"

# --- Performance / visualization knobs ---
SHOW_BASELINE_GUI = False   # baseline runs headless for speed; set True to watch it too
AI_GUI_DELAY_MS = "30"      # per-step delay (ms) for the visible AI window; "0" = max speed
SAMPLE_EVERY = 10           # collect a metrics snapshot every N steps
DASH_FPS = 12               # cap the (expensive) dashboard redraws per second

# --- Dark theme palette ---
COLOR_BG = "#0f1117"
COLOR_PANEL = "#161a22"
COLOR_TEXT = "#e6e6e6"
COLOR_GRID = "#2a2f3a"
COLOR_BASE = "#ff6b6b"      # static baseline
COLOR_AI = "#4dd4ac"        # DDQN agent
COLOR_BAR = "#3a4a63"       # non-selected Q bars
COLOR_BAR_BEST = "#4dd4ac"  # the action the agent picks


def build_sumo_cmd(gui):
    """SUMO command for one connection. GUI runs get the delay + view settings;
    the headless baseline skips both (and runs far faster)."""
    binary = "sumo-gui" if gui else "sumo"
    cmd = [binary, "-c", "sim.sumocfg", "--start", "--no-warnings", "--seed", "42"]
    if gui:
        cmd += ["--delay", AI_GUI_DELAY_MS, "--gui-settings-file", GUI_SETTINGS_FILE]
    return cmd


# 2. LIVE DASHBOARD
# Artists are created once and updated in place (set_data / set_height); the
# costly canvas redraw is throttled to DASH_FPS. This replaces the old
# clear()+replot-every-frame loop that made the window crawl.
class LiveDashboard:
    def __init__(self):
        self._apply_style()
        plt.ion()
        self.fig, (self.ax_q, self.ax_queue, self.ax_wait) = plt.subplots(3, 1, figsize=(12, 10))
        self.fig.canvas.manager.set_window_title("FYP Dashboard - Static vs DDQN")
        self.fig.subplots_adjust(top=0.90, hspace=0.55, left=0.09, right=0.97, bottom=0.07)
        self.suptitle = self.fig.suptitle("Initializing...", fontsize=15, fontweight="bold", color=COLOR_TEXT)
        self._last_draw = 0.0

        # Q-value bars (created once)
        self.bars = self.ax_q.bar(PHASE_LABELS, [0, 0, 0, 0], color=COLOR_BAR, edgecolor="none")
        self.bar_texts = [
            self.ax_q.text(b.get_x() + b.get_width() / 2, 0, "", ha="center", va="bottom",
                           color=COLOR_TEXT, fontsize=9)
            for b in self.bars
        ]
        self.ax_q.set_title("AI Decision - Q-Values per Phase", fontweight="bold")
        self.ax_q.set_ylabel("Advantage")
        self.ax_q.axhline(0, color=COLOR_GRID, linewidth=1)

        # Queue + wait time line charts (created once)
        self.l_base_q, = self.ax_queue.plot([], [], color=COLOR_BASE, lw=2, label="Static")
        self.l_ai_q, = self.ax_queue.plot([], [], color=COLOR_AI, lw=2, label="DDQN")
        self.ax_queue.set_title("Total Queue Length (halted vehicles)", fontweight="bold")
        self.ax_queue.set_ylabel("Cars queued")
        self._style_legend(self.ax_queue)

        self.l_base_w, = self.ax_wait.plot([], [], color=COLOR_BASE, lw=2, label="Static")
        self.l_ai_w, = self.ax_wait.plot([], [], color=COLOR_AI, lw=2, label="DDQN")
        self.ax_wait.set_title("Total Wait Time", fontweight="bold")
        self.ax_wait.set_xlabel("Simulation step")
        self.ax_wait.set_ylabel("Seconds")
        self._style_legend(self.ax_wait)

    @staticmethod
    def _apply_style():
        plt.rcParams.update({
            "figure.facecolor": COLOR_BG,
            "axes.facecolor": COLOR_PANEL,
            "axes.edgecolor": COLOR_GRID,
            "axes.labelcolor": COLOR_TEXT,
            "axes.titlecolor": COLOR_TEXT,
            "xtick.color": COLOR_TEXT,
            "ytick.color": COLOR_TEXT,
            "grid.color": COLOR_GRID,
            "text.color": COLOR_TEXT,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "font.size": 10,
        })

    @staticmethod
    def _style_legend(ax):
        ax.legend(loc="upper left", facecolor=COLOR_PANEL, edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT)

    def update(self, q_values, steps, base_q, ai_q, base_w, ai_w, improvement, force=False):
        # Q-value bars (cheap in-place updates)
        best = max(q_values) if len(q_values) else 0
        for bar, txt, q in zip(self.bars, self.bar_texts, q_values):
            bar.set_height(q)
            bar.set_color(COLOR_BAR_BEST if q == best else COLOR_BAR)
            txt.set_y(q)
            txt.set_text(f"{q:.2f}")
        lo, hi = min(0, min(q_values)), max(0, max(q_values))
        pad = 0.15 * (hi - lo or 1)
        self.ax_q.set_ylim(lo - pad, hi + pad)

        # Line charts
        self.l_base_q.set_data(steps, base_q)
        self.l_ai_q.set_data(steps, ai_q)
        self.ax_queue.relim(); self.ax_queue.autoscale_view()

        self.l_base_w.set_data(steps, base_w)
        self.l_ai_w.set_data(steps, ai_w)
        self.ax_wait.relim(); self.ax_wait.autoscale_view()

        # KPI header
        self.suptitle.set_text(f"Static vs DDQN   |   live wait-time improvement: {improvement:+.1f}%")
        self.suptitle.set_color(COLOR_AI if improvement >= 0 else COLOR_BASE)

        # Throttle the expensive redraw
        now = time.time()
        if force or (now - self._last_draw) >= 1.0 / DASH_FPS:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            self._last_draw = now

    def finish(self):
        plt.ioff()
        plt.show()


# 3. DUAL SIMULATION MANAGER
def run_dual_sim():
    traci.start(build_sumo_cmd(gui=SHOW_BASELINE_GUI), label="base")
    traci.start(build_sumo_cmd(gui=True), label="ai")

    c_base = traci.getConnection("base")
    c_ai = traci.getConnection("ai")

    # Same observer logic, each bound to its own simulation connection.
    obs_base = TrafficObserver(conn=c_base)
    obs_ai = TrafficObserver(conn=c_ai)

    agent = DDQNAgent(state_size=STATE_SIZE, action_size=ACTION_SIZE)
    model_path = "models/dqn_traffic_ep100.pth"

    try:
        agent.model.load_state_dict(torch.load(model_path))
        agent.model.eval()
        agent.epsilon = 0.0
        print(f"SUCCESS: Loaded trained model weights from {model_path}")
    except Exception as e:
        sys.exit(f"FATAL ERROR: Could not load weights: {e}")

    dash = LiveDashboard()

    # Synchronized history arrays
    h_steps = []
    bq_hist, aq_hist = [], []
    bw_hist, aw_hist = [], []

    base_step = 0
    ai_step = 0
    ai_current_phase = 0
    green_duration = 0
    q_vals = [0.0, 0.0, 0.0, 0.0]

    # --- TIME-SYNCHRONIZED HELPER FUNCTIONS ---
    def step_baseline_env():
        nonlocal base_step
        c_base.simulationStep()
        base_step += 1
        if base_step % SAMPLE_EVERY == 0:
            bq_hist.append(sum(c_base.lane.getLastStepHaltingNumber(l) for l in obs_base.incoming_lanes))
            bw_hist.append(sum(c_base.lane.getWaitingTime(l) for l in obs_base.incoming_lanes))

    def step_ai_env():
        nonlocal ai_step
        c_ai.simulationStep()
        ai_step += 1
        if ai_step % SAMPLE_EVERY == 0:
            aq_hist.append(sum(c_ai.lane.getLastStepHaltingNumber(l) for l in obs_ai.incoming_lanes))
            aw_hist.append(sum(c_ai.lane.getWaitingTime(l) for l in obs_ai.incoming_lanes))

    print("--- EVALUATION MATCH STARTED ---")

    while ai_step < MAX_STEPS and base_step < MAX_STEPS:
        if c_ai.simulation.getMinExpectedNumber() <= 0 and c_base.simulation.getMinExpectedNumber() <= 0:
            break

        # A. ADVANCE BASELINE SYSTEM
        if base_step <= ai_step and base_step < MAX_STEPS:
            step_baseline_env()

        # B. ADVANCE AI SYSTEM
        elif ai_step < MAX_STEPS:
            state = obs_ai.get_current_state()

            # Empty Road Verification
            if sum(state[0::3]) == 0:
                c_ai.trafficlight.setPhase(TLS_ID, ai_current_phase * 2)
                step_ai_env()
                continue

            # Emergency Preemption Sweep
            emg_override_action = obs_ai.get_emergency_override()

            if emg_override_action is not None:
                ai_current_phase = obs_ai.preempt_emergency(
                    emg_override_action, ai_current_phase, step_ai_env,
                    within_budget=lambda: ai_step < MAX_STEPS,
                )
                green_duration = 0
                continue

            # Query Neural Network Core
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                q_vals = agent.model(state_tensor)[0].numpy()

            action = np.argmax(q_vals)

            if green_duration >= MAX_GREEN_TIME:
                action = (ai_current_phase + 1) % ACTION_SIZE

            # Continuous Safe Transitions Implementation
            if action != ai_current_phase:
                ai_current_phase = obs_ai.switch_to_phase(action, ai_current_phase, step_ai_env)
                green_duration = 0
            else:
                green_duration += GREEN_STEPS

            # Keep-or-Switch green window (eval runner: no mid-green interruption)
            obs_ai.run_green(ai_current_phase, step_ai_env)

        # C. LIVE UPDATE DASHBOARD (on each new synchronized snapshot)
        current_length = min(len(bq_hist), len(aq_hist))
        if current_length > len(h_steps):
            h_steps.append(current_length * SAMPLE_EVERY)

            # Running KPI over the full history so far
            base_total = sum(bw_hist[:current_length])
            ai_total = sum(aw_hist[:current_length])
            improvement = ((base_total - ai_total) / base_total * 100) if base_total else 0.0

            # Sliding window of the last 100 snapshots for the line charts
            dash.update(
                q_vals,
                h_steps[-100:],
                bq_hist[:current_length][-100:],
                aq_hist[:current_length][-100:],
                bw_hist[:current_length][-100:],
                aw_hist[:current_length][-100:],
                improvement,
            )

    traci.close()

    final_base = sum(bw_hist) if bw_hist else 1
    final_ai = sum(aw_hist) if aw_hist else 1
    improvement = ((final_base - final_ai) / final_base) * 100
    print(f"\nFINAL REPORT EVALUATION: The Dynamic Keep/Switch AI improved traffic by {improvement:.2f}%!")

    if h_steps:
        n = min(len(bq_hist), len(aq_hist))
        dash.update(
            q_vals, h_steps[-100:],
            bq_hist[:n][-100:], aq_hist[:n][-100:],
            bw_hist[:n][-100:], aw_hist[:n][-100:],
            improvement, force=True,
        )
    dash.finish()


if __name__ == "__main__":
    run_dual_sim()
