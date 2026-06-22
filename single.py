import os
import sys
import torch
import traci
from state_collector import TrafficObserver
from agent import DDQNAgent
from train import MAX_GREEN_TIME

# Each phase/action maps to the incoming lanes it serves
PHASE_LANES = {
    0: ["E5_0", "E5_1"],    # North
    1: ["E4_0", "E4_1"],    # East
    2: ["E6_0", "E6_1"],    # South
    3: ["-E3_0", "-E3_1"],  # West
}

# 1. SETUP & CONFIGURATION
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

MAX_STEPS = 3600
SUMO_CMD = ["sumo-gui", "-c", "sim.sumocfg", "--start", "--delay", "200"]

def run_static():
    """Runs the traditional fixed-time traffic light (No AI)."""
    print("\n--- Starting Static Baseline Run ---")
    traci.start(SUMO_CMD)
    observer = TrafficObserver()
    total_wait = 0

    for step in range(MAX_STEPS):
        if traci.simulation.getMinExpectedNumber() <= 0:
            break
        traci.simulationStep()
        total_wait += sum(traci.lane.getWaitingTime(l) for l in observer.incoming_lanes)

    traci.close()
    print("\n==================================================")
    print("STATIC CONTROLLER COMPLETED")
    print(f"Total Cumulative Wait Time: {total_wait} seconds")
    print("==================================================")

def run_ai():
    """Runs the intersection using the trained Double DQN with safe transitions."""
    print("\n--- Starting AI (DDQN) Run ---")
    model_path = "models/dqn_traffic_ep100.pth"

    agent = DDQNAgent(state_size=24, action_size=4)
    try:
        agent.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        agent.model.eval()
        agent.epsilon = 0.0
        print(f"SUCCESS: Loaded trained DDQN from {model_path}")
    except Exception as e:
        sys.exit(f"FATAL ERROR: Could not load {model_path}. Did you train the model? ({e})")

    traci.start(SUMO_CMD)
    observer = TrafficObserver()
    total_wait = 0
    current_phase = 0
    green_duration = 0
    step = 0

    def wait_now():
        return sum(traci.lane.getWaitingTime(l) for l in observer.incoming_lanes)

    while step < MAX_STEPS:
        if traci.simulation.getMinExpectedNumber() <= 0:
            break

        state = observer.get_current_state()

        # A. Empty road: hold and skip the AI
        if sum(state[0::3]) == 0:
            traci.trafficlight.setPhase("J2", current_phase * 2)
            traci.simulationStep()
            step += 1
            total_wait += wait_now()
            continue

        # B. Emergency preemption
        emg_override_action = None
        best_dist, best_wait = 999, -1
        for lane_id in observer.incoming_lanes:
            has_emg, dist, wait = observer.get_emergency_details(lane_id)
            if has_emg and dist < 100:
                candidate = None
                if "E5" in lane_id: candidate = 0
                elif "E4" in lane_id: candidate = 1
                elif "E6" in lane_id: candidate = 2
                elif "-E3" in lane_id: candidate = 3
                if candidate is not None:
                    if abs(dist - best_dist) < 5.0:
                        if wait > best_wait:
                            emg_override_action, best_dist, best_wait = candidate, dist, wait
                    elif dist < best_dist:
                        emg_override_action, best_dist, best_wait = candidate, dist, wait

        if emg_override_action is not None:
            if emg_override_action != current_phase:
                traci.trafficlight.setPhase("J2", (current_phase * 2) + 1)
                for _ in range(3):
                    traci.simulationStep(); step += 1; total_wait += wait_now()
                current_phase = emg_override_action

            traci.trafficlight.setPhase("J2", current_phase * 2)
            served_lanes = PHASE_LANES[current_phase]
            while step < MAX_STEPS:
                emg_present = any(
                    traci.vehicle.getVehicleClass(v) == "emergency"
                    for l in served_lanes
                    for v in traci.lane.getLastStepVehicleIDs(l)
                )
                if not emg_present:
                    break
                traci.simulationStep(); step += 1; total_wait += wait_now()
            for _ in range(4):
                traci.simulationStep(); step += 1; total_wait += wait_now()
            green_duration = 0
            continue

        # C. AI decision + max-green cap
        action = agent.act(state)
        if green_duration >= MAX_GREEN_TIME:
            action = (current_phase + 1) % 4

        # D. Safe yellow transition
        if action != current_phase:
            traci.trafficlight.setPhase("J2", (current_phase * 2) + 1)
            for _ in range(3):
                traci.simulationStep(); step += 1; total_wait += wait_now()
            current_phase = action
            green_duration = 0
        else:
            green_duration += 2

        # E. Run the chosen green for 2 seconds
        traci.trafficlight.setPhase("J2", current_phase * 2)
        for _ in range(2):
            traci.simulationStep(); step += 1; total_wait += wait_now()

    traci.close()
    print("\n==================================================")
    print("AI CONTROLLER COMPLETED")
    print(f"Total Cumulative Wait Time: {total_wait} seconds")
    print("==================================================")

if __name__ == "__main__":
    while True:
        print("\n=======================================")
        print("    FYP Traffic Simulation Runner      ")
        print("=======================================")
        print("1. Run Static Controller (Normal)")
        print("2. Run AI Controller (DDQN)")
        print("3. Exit")
        
        choice = input("Enter your choice (1, 2, or 3): ")

        if choice == '1':
            run_static()
        elif choice == '2':
            run_ai()
        elif choice == '3':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")