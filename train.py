import os
import sys
import time
import torch
import traci
from generate_demand import generate_random_training_demand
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

# 1. SIMULATION SETTINGS
SUMO_CMD = ["sumo", "-c", "train.sumocfg", "--start", "--quit-on-end", "--no-warnings", "--time-to-teleport", "-1"]
EPISODES = 100
BATCH_SIZE = 64

def run_training_episode(episode, agent, observer):
    """Runs a single episode utilizing the continuous Keep-or-Switch framework."""
    generate_random_training_demand()
    traci.start(SUMO_CMD)

    state = observer.get_current_state()
    total_reward = 0
    prev_wait = 0

    current_phase = 0 # Track active green phase index (0, 1, 2, 3)
    green_duration = 0 # Track how long the current lane has been green
    step = 0

    while step < MAX_STEPS:
        if traci.simulation.getMinExpectedNumber() <= 0:
            break

        # A. TRAFFIC-DEMAND GATEKEEPER
        # If intersection is completely empty, hold current light and skip AI query
        if sum(state[0::3]) == 0:
            traci.trafficlight.setPhase(TLS_ID, current_phase * 2)
            traci.simulationStep()
            step += 1
            state = observer.get_current_state()
            prev_wait = sum(state[1::3])
            continue

        # B. EMERGENCY PREEMPTION OVERRIDE (Scans every step)
        emg_override_action = observer.get_emergency_override()

        if emg_override_action is not None:
            # If ambulance is on a red lane, force transition safely
            if emg_override_action != current_phase:
                # Yellow clearance phase
                traci.trafficlight.setPhase(TLS_ID, (current_phase * 2) + 1)
                for _ in range(YELLOW_STEPS):
                    traci.simulationStep()
                    step += 1
                current_phase = emg_override_action

            # Lock Green light until ambulance clears the intersection
            traci.trafficlight.setPhase(TLS_ID, current_phase * 2)

            # Hold green only until the ambulance on THIS direction clears.
            # Watching every lane deadlocked when a second ambulance sat on a red approach.
            while step < MAX_STEPS and observer.emergency_present_in_phase(current_phase):
                traci.simulationStep()
                step += 1

            # Safety buffer for full junction clearing
            for _ in range(EMG_CLEAR_BUFFER_STEPS):
                traci.simulationStep()
                step += 1

            state = observer.get_current_state()
            prev_wait = sum(state[1::3])
            green_duration = 0
            continue

        # C. AI AGENT DECISION LAYER
        action = agent.act(state)

        # Enforce hard safety cap constraint
        if green_duration >= MAX_GREEN_TIME:
            # Force switch to next sequential phase if AI gets greedy/stuck
            action = (current_phase + 1) % ACTION_SIZE

        # D. TRANSITION LOGIC EXECUTION (Safe Yellow Transitions)
        if action != current_phase:
            # 1. Trigger corresponding Yellow Phase (Green Phase index * 2 + 1)
            yellow_phase_index = (current_phase * 2) + 1
            traci.trafficlight.setPhase(TLS_ID, yellow_phase_index)

            # 2. Run yellow light. Cross-traffic stops, wait times build up!
            for _ in range(YELLOW_STEPS):
                traci.simulationStep()
                step += 1

            # Update state parameters to reflect the switch
            current_phase = action
            green_duration = 0
        else:
            # If keeping phase, increment duration counter
            green_duration += GREEN_STEPS

        # E. EXECUTE THE CHOSEN ACTION (Green light runs for GREEN_STEPS seconds)
        traci.trafficlight.setPhase(TLS_ID, current_phase * 2)
        for _ in range(GREEN_STEPS):
            # Interception Check: Wake up if ambulance appears!
            if observer.emergency_in_range():
                break # Break out of the green early to switch the light!

            traci.simulationStep()
            step += 1

        # F. OBSERVE NEW STATE & CALCULATE REWARD
        next_state = observer.get_current_state()
        current_wait = sum(next_state[1::3])

        # Global reward calculation (incorporates penalty of the yellow light duration delay)
        reward = -(current_wait - prev_wait)

        # Store experience to replay buffer
        done = (step >= MAX_STEPS - 5)
        agent.remember(state, action, reward, next_state, done)
        agent.replay(BATCH_SIZE)

        state = next_state
        prev_wait = current_wait
        total_reward += reward

    traci.close()
    sys.stdout.flush()
    agent.decay_epsilon()

    print(f"Episode: {episode+1}/{EPISODES} | Total Reward: {total_reward:.2f} | Epsilon: {agent.epsilon:.2f}")

if __name__ == "__main__":
    if not os.path.exists("models"):
        os.makedirs("models")

    agent = DDQNAgent(state_size=STATE_SIZE, action_size=ACTION_SIZE)
    observer = TrafficObserver()

    print("Starting Continuous Yellow-Enforced DDQN Training...")
    for e in range(EPISODES):
        run_training_episode(e, agent, observer)

        if (e + 1) % 10 == 0:
            torch.save(agent.model.state_dict(), f"models/dqn_traffic_ep{e+1}.pth")
            print(f"--> Saved model checkpoint to models/dqn_traffic_ep{e+1}.pth")
