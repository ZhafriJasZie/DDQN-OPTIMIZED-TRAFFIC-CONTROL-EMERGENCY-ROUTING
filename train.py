import os
import sys
import time
import torch
import traci
from generate_demand import generate_random_training_demand
from state_collector import TrafficObserver
from agent import DDQNAgent

# 1. SIMULATION SETTINGS
SUMO_CMD = ["sumo", "-c", "train.sumocfg", "--start", "--quit-on-end", "--no-warnings", "--time-to-teleport", "-1"]
MAX_STEPS = 3600
EPISODES = 100  
BATCH_SIZE = 64
MAX_GREEN_TIME = 60 # Hard safety cap to prevent starving other lanes

# Each phase/action maps to the incoming lanes it serves
PHASE_LANES = {
    0: ["E5_0", "E5_1"],    # North
    1: ["E4_0", "E4_1"],    # East
    2: ["E6_0", "E6_1"],    # South
    3: ["-E3_0", "-E3_1"],  # West
}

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
            traci.trafficlight.setPhase("J2", current_phase * 2)
            traci.simulationStep()
            step += 1
            state = observer.get_current_state()
            prev_wait = sum(state[1::3])
            continue

        # B. EMERGENCY PREEMPTION OVERRIDE (Scans every step)
        emg_override_action = None
        best_dist = 999     # Track the closest distance found so far
        best_wait = -1      # Track the longest wait time found so far

        for lane_id in observer.incoming_lanes:
            # Unpack all 3 variables (requires the updated state_collector)
            has_emg, dist, wait = observer.get_emergency_details(lane_id)
            
            if has_emg and dist < 100:
                
                # 1. Map the lane to its corresponding phase action
                candidate_action = None
                if "E5" in lane_id: candidate_action = 0
                elif "E4" in lane_id: candidate_action = 1
                elif "E6" in lane_id: candidate_action = 2
                elif "-E3" in lane_id: candidate_action = 3
                
                # 2. Priority Logic Check
                if candidate_action is not None:
                    
                    # TIE BREAKER: Are they roughly the same distance? (within 5 meters)
                    if abs(dist - best_dist) < 5.0:
                        # If it's a tie, the oldest (longest wait time) wins
                        if wait > best_wait:
                            emg_override_action = candidate_action
                            best_dist = dist
                            best_wait = wait
                            
                    # STRICT DISTANCE: Is this EV definitively closer than the previous best?
                    elif dist < best_dist:
                        emg_override_action = candidate_action
                        best_dist = dist
                        best_wait = wait
                
        if emg_override_action is not None:
            # If ambulance is on a red lane, force transition safely
            if emg_override_action != current_phase:
                # Yellow clearance phase
                traci.trafficlight.setPhase("J2", (current_phase * 2) + 1)
                for _ in range(3):
                    traci.simulationStep()
                    step += 1
                current_phase = emg_override_action
            
            # Lock Green light until ambulance clears the intersection
            traci.trafficlight.setPhase("J2", current_phase * 2)
            
            # Hold green only until the ambulance on THIS direction clears.
            # Watching every lane deadlocked when a second ambulance sat on a red approach.
            served_lanes = PHASE_LANES[current_phase]
            while step < MAX_STEPS:
                emg_present = False
                for lane_id in served_lanes:
                    vehs = traci.lane.getLastStepVehicleIDs(lane_id)
                    if any(traci.vehicle.getVehicleClass(v) == "emergency" for v in vehs):
                        emg_present = True
                        break
                if not emg_present:
                    break
                traci.simulationStep()
                step += 1
            
            # 4-second safety buffer for full junction clearing
            for _ in range(4):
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
            action = (current_phase + 1) % 4

        # D. TRANSITION LOGIC EXECUTION (Safe Yellow Transitions)
        if action != current_phase:
            # 1. Trigger corresponding Yellow Phase (Green Phase index * 2 + 1)
            yellow_phase_index = (current_phase * 2) + 1
            traci.trafficlight.setPhase("J2", yellow_phase_index)
            
            # 2. Run yellow light for 3 seconds. Cross-traffic stops, wait times build up!
            for _ in range(3):
                traci.simulationStep()
                step += 1
            
            # Update state parameters to reflect the switch
            current_phase = action
            green_duration = 0
        else:
            # If keeping phase, increment duration counter
            green_duration += 2

        # E. EXECUTE THE CHOSEN ACTION (Green light runs for 2 seconds)
        traci.trafficlight.setPhase("J2", current_phase * 2)
        for _ in range(2):
            # Interception Check: Wake up if ambulance appears!
            emg_detected = False
            for lane_id in observer.incoming_lanes:
                has_emg, dist, _ = observer.get_emergency_details(lane_id)
                if has_emg and dist < 100:
                    emg_detected = True
                    break
            if emg_detected:
                break # Break out of the 5-second green early to switch the light!
                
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

    agent = DDQNAgent(state_size=24, action_size=4)
    observer = TrafficObserver()

    print("Starting Continuous Yellow-Enforced DDQN Training...")
    for e in range(EPISODES):
        run_training_episode(e, agent, observer)
        
        if (e + 1) % 10 == 0:
            torch.save(agent.model.state_dict(), f"models/dqn_traffic_ep{e+1}.pth")
            print(f"--> Saved model checkpoint to models/dqn_traffic_ep{e+1}.pth")