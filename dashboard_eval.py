import os
import sys
import torch
import traci
import numpy as np
import matplotlib.pyplot as plt
from agent import DDQNAgent
from state_collector import TrafficObserver

# Each phase/action maps to the incoming lanes it serves
PHASE_LANES = {
    0: ["E5_0", "E5_1"],    # North
    1: ["E4_0", "E4_1"],    # East
    2: ["E6_0", "E6_1"],    # South
    3: ["-E3_0", "-E3_1"],  # West
}

# 1. ENVIRONMENT CONFIGURATION
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

INCOMING_LANES = ["E5_0", "E5_1", "E4_0", "E4_1", "E6_0", "E6_1", "-E3_0", "-E3_1"]
PHASE_LABELS = ["North (0)", "East (1)", "South (2)", "West (3)"]
MAX_GREEN_TIME = 60 

# 2. DASHBOARD ENGINE SETUP
def setup_dashboard():
    plt.ion() 
    plt.style.use('ggplot')
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
    fig.canvas.manager.set_window_title('FYP Diagnostic Dashboard: Static vs Continuous AI')
    fig.tight_layout(pad=4.0)
    return fig, ax1, ax2, ax3

def update_dashboard(fig, ax1, ax2, ax3, q_values, history_steps, base_q, ai_q, base_w, ai_w):
    ax1.clear()
    ax1.set_title("Real-Time AI Decision Matrix (Q-Values)", fontweight='bold')
    ax1.set_ylabel("Advantage Score")
    colors = ['#3498db' if q != max(q_values) else '#2ecc71' for q in q_values]
    bars = ax1.bar(PHASE_LABELS, q_values, color=colors)
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval, f'{yval:.2f}', va='bottom', ha='center')

    ax2.clear()
    ax2.set_title("Total Queue Length (Halted Vehicles)", fontweight='bold')
    ax2.set_ylabel("Cars in Queue")
    ax2.plot(history_steps, base_q, label="Static Baseline", color="#e74c3c", linewidth=2)
    ax2.plot(history_steps, ai_q, label="DDQN Agent", color="#2980b9", linewidth=2)
    ax2.legend(loc="upper left")

    ax3.clear()
    ax3.set_title("Total Wait Time (Seconds)", fontweight='bold')
    ax3.set_xlabel("Simulation Step")
    ax3.set_ylabel("Total Wait Time")
    ax3.plot(history_steps, base_w, label="Static Baseline", color="#e74c3c", linewidth=2)
    ax3.plot(history_steps, ai_w, label="DDQN Agent", color="#2980b9", linewidth=2)
    ax3.legend(loc="upper left")
    
    fig.canvas.draw()
    plt.pause(0.001)

# 3. DUAL SIMULATION MANAGER
def run_dual_sim():
    traci.start(["sumo-gui", "-c", "sim.sumocfg", "--start", "--delay", "50", "--seed", "42"], label="base")
    traci.start(["sumo-gui", "-c", "sim.sumocfg", "--start", "--delay", "50", "--seed", "42"], label="ai")
    
    c_base = traci.getConnection("base")
    c_ai = traci.getConnection("ai")
    
    obs_base = TrafficObserver()
    obs_ai = TrafficObserver()
    obs_base.incoming_lanes = INCOMING_LANES
    obs_ai.incoming_lanes = INCOMING_LANES

    agent = DDQNAgent(state_size=24, action_size=4)
    model_path = "models/dqn_traffic_ep100.pth"
    
    try:
        agent.model.load_state_dict(torch.load(model_path))
        agent.model.eval()
        agent.epsilon = 0.0 
        print(f"SUCCESS: Loaded trained model weights from {model_path}")
    except Exception as e:
        sys.exit(f"FATAL ERROR: Could not load weights: {e}")

    fig, ax1, ax2, ax3 = setup_dashboard()
    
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
        if base_step % 10 == 0:
            base_queue = sum([c_base.lane.getLastStepHaltingNumber(l) for l in INCOMING_LANES])
            base_wait = sum([c_base.lane.getWaitingTime(l) for l in INCOMING_LANES])
            bq_hist.append(base_queue)
            bw_hist.append(base_wait)

    def step_ai_env():
        nonlocal ai_step
        c_ai.simulationStep()
        ai_step += 1
        if ai_step % 10 == 0:
            ai_queue = sum([c_ai.lane.getLastStepHaltingNumber(l) for l in INCOMING_LANES])
            ai_wait = sum([c_ai.lane.getWaitingTime(l) for l in INCOMING_LANES])
            aq_hist.append(ai_queue)
            aw_hist.append(ai_wait)

    print("--- EVALUATION MATCH STARTED ---")
    
    while ai_step < 3600 and base_step < 3600:
        if c_ai.simulation.getMinExpectedNumber() <= 0 and c_base.simulation.getMinExpectedNumber() <= 0:
            break

        # A. ADVANCE BASELINE SYSTEM
        if base_step <= ai_step and base_step < 3600:
            step_baseline_env()

        # B. ADVANCE AI SYSTEM
        elif ai_step < 3600:
            state = []
            for lane in INCOMING_LANES:
                q = c_ai.lane.getLastStepHaltingNumber(lane)
                w = c_ai.lane.getWaitingTime(lane)
                emg = 0
                for v in c_ai.lane.getLastStepVehicleIDs(lane):
                    if c_ai.vehicle.getVehicleClass(v) == "emergency":
                        emg = 1
                        break
                state.extend([q, w, emg])

            # Empty Road Verification
            if sum(state[0::3]) == 0:
                c_ai.trafficlight.setPhase("J2", ai_current_phase * 2)
                step_ai_env()
                continue

            # Emergency Preemption Sweep
            emg_override_action = None
            best_dist = 999
            best_wait = -1

            for lane_id in INCOMING_LANES:
                vehs = c_ai.lane.getLastStepVehicleIDs(lane_id)
                for v in vehs:
                    if c_ai.vehicle.getVehicleClass(v) == "emergency":
                        lane_len = c_ai.lane.getLength(lane_id)
                        pos = c_ai.vehicle.getLanePosition(v)
                        dist = lane_len - pos
                        wait = c_ai.vehicle.getWaitingTime(v)
                        
                        if dist < 100:
                            candidate_action = None
                            if "E5" in lane_id: candidate_action = 0
                            elif "E4" in lane_id: candidate_action = 1
                            elif "E6" in lane_id: candidate_action = 2
                            elif "-E3" in lane_id: candidate_action = 3
                            
                            if candidate_action is not None:
                                # TIE BREAKER: Within 5 meters?
                                if abs(dist - best_dist) < 5.0:
                                    if wait > best_wait:
                                        emg_override_action = candidate_action
                                        best_dist = dist
                                        best_wait = wait
                                # STRICT DISTANCE: Closer?
                                elif dist < best_dist:
                                    emg_override_action = candidate_action
                                    best_dist = dist
                                    best_wait = wait

            if emg_override_action is not None:
                if emg_override_action != ai_current_phase:
                    c_ai.trafficlight.setPhase("J2", (ai_current_phase * 2) + 1)
                    for _ in range(3):
                        step_ai_env()
                    ai_current_phase = emg_override_action
                
                c_ai.trafficlight.setPhase("J2", ai_current_phase * 2)

                served_lanes = PHASE_LANES[ai_current_phase]
                while ai_step < 3600:
                    emg_present = False
                    for lane_id in served_lanes:
                        vehs = c_ai.lane.getLastStepVehicleIDs(lane_id)
                        if any(c_ai.vehicle.getVehicleClass(v) == "emergency" for v in vehs):
                            emg_present = True
                            break
    
                    if not emg_present:
                        break # Ambulance has cleared the lane
        
                    step_ai_env() # Uses your synchronized helper function
                
                # 4-second safety buffer for full junction clearing
                for _ in range(4):
                    step_ai_env()
                    
                green_duration = 0
                continue

            # Query Neural Network Core
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                q_vals = agent.model(state_tensor)[0].numpy()
            
            action = np.argmax(q_vals)

            if green_duration >= MAX_GREEN_TIME:
                action = (ai_current_phase + 1) % 4

            # Continuous Safe Transitions Implementation
            if action != ai_current_phase:
                c_ai.trafficlight.setPhase("J2", (ai_current_phase * 2) + 1)
                for _ in range(3):
                    step_ai_env()
                ai_current_phase = action
                green_duration = 0
            else:
                green_duration += 2

            # FIXED: 2-Second Keep-or-Switch Loop
            c_ai.trafficlight.setPhase("J2", ai_current_phase * 2)
            for _ in range(2):
                step_ai_env()

        # C. LIVE UPDATE DASHBOARD (Triggered on clean step intersections)
        current_length = min(len(bq_hist), len(aq_hist))
        if current_length > len(h_steps):
            latest_milestone = current_length * 10
            h_steps.append(latest_milestone)
            
            # Maintain a sliding window of the last 100 snapshots
            vis_steps = list(h_steps)[-100:]
            vis_bq = bq_hist[:current_length][-100:]
            vis_aq = aq_hist[:current_length][-100:]
            vis_bw = bw_hist[:current_length][-100:]
            vis_aw = aw_hist[:current_length][-100:]

            update_dashboard(fig, ax1, ax2, ax3, q_vals, vis_steps, vis_bq, vis_aq, vis_bw, vis_aw)

    traci.close()
    
    final_base = sum(bw_hist) if bw_hist else 1
    final_ai = sum(aw_hist) if aw_hist else 1
    improvement = ((final_base - final_ai) / final_base) * 100
    print(f"\nFINAL REPORT EVALUATION: The Dynamic Keep/Switch AI improved traffic by {improvement:.2f}%!")
    
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    run_dual_sim()