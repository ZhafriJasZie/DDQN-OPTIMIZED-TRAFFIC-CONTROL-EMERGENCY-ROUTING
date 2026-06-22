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
    GREEN_STEPS,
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

    def advance():
        # One simulation step plus this episode's step bookkeeping.
        nonlocal step
        traci.simulationStep()
        step += 1

    while step < MAX_STEPS:
        if traci.simulation.getMinExpectedNumber() <= 0:
            break

        # A. TRAFFIC-DEMAND GATEKEEPER
        # If intersection is completely empty, hold current light and skip AI query
        if sum(state[0::3]) == 0:
            traci.trafficlight.setPhase(TLS_ID, current_phase * 2)
            advance()
            state = observer.get_current_state()
            prev_wait = sum(state[1::3])
            continue

        # B. EMERGENCY PREEMPTION OVERRIDE (Scans every step)
        emg_override_action = observer.get_emergency_override()

        if emg_override_action is not None:
            current_phase = observer.preempt_emergency(
                emg_override_action, current_phase, advance,
                within_budget=lambda: step < MAX_STEPS,
            )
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
            current_phase = observer.switch_to_phase(action, current_phase, advance)
            green_duration = 0
        else:
            # If keeping phase, increment duration counter
            green_duration += GREEN_STEPS

        # E. EXECUTE THE CHOSEN ACTION (interrupt the green early if an EV appears)
        observer.run_green(current_phase, advance, intercept=True)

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
