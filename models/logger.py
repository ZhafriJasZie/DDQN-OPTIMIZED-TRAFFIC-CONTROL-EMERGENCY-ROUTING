import traci

def run_simulation_with_logging(end_time=3600):
    # Simulation parameters
    step = 0
    interval = 60  # Reporting interval (e.g., every 60 steps/seconds)
    
    # Accumulators for the reporting window
    cumulative_waiting_time = 0
    cumulative_car_count = 0
    emergency_detected = False

    # Respect the end_time from your sumocfg
    while traci.simulation.getTime() < end_time:
        traci.simulationStep()
        step += 1
        
        # 1. Gather current vehicle IDs
        vehicle_ids = traci.vehicle.getIDList()
        current_car_count = len(vehicle_ids)
        cumulative_car_count += current_car_count
        
        for veh_id in vehicle_ids:
            # 2. Accumulate waiting time (Required for your 20-30% improvement metric) 
            cumulative_waiting_time += traci.vehicle.getWaitingTime(veh_id)
            
            # 3. Detect Emergency Vehicles (Objective: Priority Handling) [cite: 34, 47]
            # Use vClass for consistency with the rest of the codebase.
            if traci.vehicle.getVehicleClass(veh_id) == "emergency":
                emergency_detected = True

        # 4. Report by Step Range every 'interval'
        if step % interval == 0:
            avg_car_count = cumulative_car_count / interval
            avg_waiting_time = cumulative_waiting_time / cumulative_car_count if cumulative_car_count > 0 else 0
            
            start_step = step - interval
            print(f"--- Step {start_step} - {step} Report ---")
            print(f"Average Car Count: {avg_car_count:.2f}")
            print(f"Average Waiting Time: {avg_waiting_time:.2f} s")
            print(f"Emergency Vehicle Detected: {'YES' if emergency_detected else 'NO'}")
            print("-" * 30)
            
            # Reset accumulators for the next interval
            cumulative_waiting_time = 0
            cumulative_car_count = 0
            emergency_detected = False

    print("Simulation limit reached. Closing TraCI...")
    traci.close()

if __name__ == "__main__":
    # Start TraCI with your specific config file
    traci.start(["sumo-gui", "-c", "sim.sumocfg"])
    run_simulation_with_logging(end_time=3600)
