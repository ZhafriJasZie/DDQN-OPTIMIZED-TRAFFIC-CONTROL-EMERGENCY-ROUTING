import traci

class TrafficObserver:
    def __init__(self):
        # The 8 incoming lanes for 4-way intersection 'J2'
        # These IDs match intersection.net.xml file
        self.incoming_lanes = [
            "E5_0", "E5_1",  # North (Incoming)
            "E4_0", "E4_1",  # East (Incoming)
            "E6_0", "E6_1",  # South (Incoming)
            "-E3_0", "-E3_1" # West (Incoming)
        ]

    def get_current_state(self):
        """
        Gathers lane-by-lane data. This is what the computer 'sees'.
        """
        full_state_vector = []
        
        for lane in self.incoming_lanes:
            # 1. SEE QUEUE LENGTH: Count vehicles speed < 0.1 m/s 
            queue = traci.lane.getLastStepHaltingNumber(lane)
            
            # 2. SEE WAITING TIME: Cumulative delay in this lane
            wait = traci.lane.getWaitingTime(lane)
            
            # 3. SEE EMERGENCY CARS: Priority detection
            has_emergency = 0
            vehicle_ids = traci.lane.getLastStepVehicleIDs(lane)
            for vid in vehicle_ids:
                if traci.vehicle.getVehicleClass(vid) == "emergency":
                    has_emergency = 1
                    break
            
            # Append this lane's 'Vision' to the total state vector
            # Vector format per lane: [Queue, Wait, Emergency_Flag]
            full_state_vector.extend([queue, wait, has_emergency])
            
        return full_state_vector
    
    def get_emergency_details(self, lane_id):
        vehs = traci.lane.getLastStepVehicleIDs(lane_id)
        emergency_detected = False
        distance_to_junction = 999 
        wait_time = 0 # NEW: Track how long the EV has been waiting
        
        for v in vehs:
            if traci.vehicle.getVehicleClass(v) == "emergency":
                emergency_detected = True
                lane_len = traci.lane.getLength(lane_id)
                pos = traci.vehicle.getLanePosition(v)
                dist = lane_len - pos
                w_time = traci.vehicle.getWaitingTime(v) # Get wait time from SUMO
                
                # If there are multiple EVs in the SAME lane, track the closest one
                if dist < distance_to_junction:
                    distance_to_junction = dist
                    wait_time = w_time
                    
        return emergency_detected, distance_to_junction, wait_time