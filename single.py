import os
import sys
import torch
import traci
from state_collector import (
    TrafficObserver,
    TLS_ID,
    STATE_SIZE,
    ACTION_SIZE,
    MAX_STEPS,
    MAX_GREEN_TIME,
    YELLOW_STEPS,
    GREEN_STEPS,
    EMG_CLEAR_BUFFER_STEPS,
)
from agent import DDQNAgent

# 1. SETUP & CONFIGURATION
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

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

    agent = DDQNAgent(state_size=STATE_SIZE, action_size=ACTION_SIZE)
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
            traci.trafficlight.setPhase(TLS_ID, current_phase * 2)
            traci.simulationStep()
            step += 1
            total_wait += wait_now()
            continue

        # B. Emergency preemption
        emg_override_action = observer.get_emergency_override()

        if emg_override_action is not None:
            if emg_override_action != current_phase:
                traci.trafficlight.setPhase(TLS_ID, (current_phase * 2) + 1)
                for _ in range(YELLOW_STEPS):
                    traci.simulationStep(); step += 1; total_wait += wait_now()
                current_phase = emg_override_action

            traci.trafficlight.setPhase(TLS_ID, current_phase * 2)
            while step < MAX_STEPS and observer.emergency_present_in_phase(current_phase):
                traci.simulationStep(); step += 1; total_wait += wait_now()
            for _ in range(EMG_CLEAR_BUFFER_STEPS):
                traci.simulationStep(); step += 1; total_wait += wait_now()
            green_duration = 0
            continue

        # C. AI decision + max-green cap
        action = agent.act(state)
        if green_duration >= MAX_GREEN_TIME:
            action = (current_phase + 1) % ACTION_SIZE

        # D. Safe yellow transition
        if action != current_phase:
            traci.trafficlight.setPhase(TLS_ID, (current_phase * 2) + 1)
            for _ in range(YELLOW_STEPS):
                traci.simulationStep(); step += 1; total_wait += wait_now()
            current_phase = action
            green_duration = 0
        else:
            green_duration += GREEN_STEPS

        # E. Run the chosen green for GREEN_STEPS seconds
        traci.trafficlight.setPhase(TLS_ID, current_phase * 2)
        for _ in range(GREEN_STEPS):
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
