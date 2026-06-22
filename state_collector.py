import traci

# ============================================================================
# SHARED CONFIGURATION
# Single source of truth for the intersection layout, control timing, and
# emergency-preemption thresholds. train.py, single.py and dashboard_eval.py
# all import from here so these values are never redefined per-file.
# ============================================================================

# Traffic-light (junction) id inside intersection.net.xml
TLS_ID = "J2"

# Each phase/action maps to the incoming lanes it serves.
# Green phase index in the .net.xml tlLogic = action * 2, yellow = action * 2 + 1.
PHASE_LANES = {
    0: ["E5_0", "E5_1"],    # North
    1: ["E4_0", "E4_1"],    # East
    2: ["E6_0", "E6_1"],    # South
    3: ["-E3_0", "-E3_1"],  # West
}

# Derived from PHASE_LANES so the lane lists are written down only once.
# Order (N, E, S, W) defines the state-vector layout the models were trained on.
INCOMING_LANES = [lane for lanes in PHASE_LANES.values() for lane in lanes]
LANE_TO_ACTION = {lane: action for action, lanes in PHASE_LANES.items() for lane in lanes}

ACTION_SIZE = len(PHASE_LANES)          # 4 phases
STATE_SIZE = len(INCOMING_LANES) * 3    # [queue, wait, emergency] per lane = 24

# --- Control / timing (1 sim step == 1 second) ---
MAX_STEPS = 3600                # Episode / simulation horizon
MAX_GREEN_TIME = 60             # Hard cap before forcing a phase switch
YELLOW_STEPS = 3               # Yellow clearance duration on a switch
GREEN_STEPS = 2               # Green "keep-or-switch" decision window
EMG_CLEAR_BUFFER_STEPS = 4     # Extra steps after an EV clears the junction

# --- Emergency preemption ---
EMG_DETECTION_RANGE = 100      # metres: only react to EVs this close to the junction
EMG_TIE_BREAK_DIST = 5.0       # metres: EVs within this gap count as "equally close"


class TrafficObserver:
    """Reads the intersection state through a TraCI connection.

    `conn` defaults to the global ``traci`` module (single-connection runs like
    train.py / single.py). For multi-connection runs (dashboard_eval.py) pass the
    labelled connection from ``traci.getConnection(label)`` so the same logic can
    observe either simulation.
    """

    def __init__(self, conn=traci):
        self.conn = conn
        # The 8 incoming lanes for the 4-way intersection (IDs match the net file).
        self.incoming_lanes = list(INCOMING_LANES)

    def get_current_state(self):
        """Gathers lane-by-lane data. This is what the agent 'sees'."""
        full_state_vector = []

        for lane in self.incoming_lanes:
            # 1. SEE QUEUE LENGTH: Count vehicles with speed < 0.1 m/s
            queue = self.conn.lane.getLastStepHaltingNumber(lane)

            # 2. SEE WAITING TIME: Cumulative delay in this lane
            wait = self.conn.lane.getWaitingTime(lane)

            # 3. SEE EMERGENCY CARS: Priority detection
            has_emergency = 0
            for vid in self.conn.lane.getLastStepVehicleIDs(lane):
                if self.conn.vehicle.getVehicleClass(vid) == "emergency":
                    has_emergency = 1
                    break

            # Vector format per lane: [Queue, Wait, Emergency_Flag]
            full_state_vector.extend([queue, wait, has_emergency])

        return full_state_vector

    def get_emergency_details(self, lane_id):
        """Returns (emergency_present, distance_to_junction, wait_time) for a lane.

        Tracks the closest emergency vehicle if several share the lane.
        """
        emergency_detected = False
        distance_to_junction = 999
        wait_time = 0

        for v in self.conn.lane.getLastStepVehicleIDs(lane_id):
            if self.conn.vehicle.getVehicleClass(v) == "emergency":
                emergency_detected = True
                lane_len = self.conn.lane.getLength(lane_id)
                pos = self.conn.vehicle.getLanePosition(v)
                dist = lane_len - pos
                w_time = self.conn.vehicle.getWaitingTime(v)

                if dist < distance_to_junction:
                    distance_to_junction = dist
                    wait_time = w_time

        return emergency_detected, distance_to_junction, wait_time

    def get_emergency_override(self):
        """Scans every approach and returns the phase/action an approaching EV
        should be served by, or ``None`` if no EV is within range.

        Priority: the closest EV wins; ties (within EMG_TIE_BREAK_DIST) go to the
        one that has been waiting longest.
        """
        override_action = None
        best_dist = float("inf")  # closest distance found so far
        best_wait = -1            # longest wait time found so far

        for lane_id in self.incoming_lanes:
            has_emg, dist, wait = self.get_emergency_details(lane_id)
            if not (has_emg and dist < EMG_DETECTION_RANGE):
                continue

            candidate_action = LANE_TO_ACTION.get(lane_id)
            if candidate_action is None:
                continue

            # TIE BREAKER: roughly the same distance -> oldest (longest wait) wins
            if abs(dist - best_dist) < EMG_TIE_BREAK_DIST:
                if wait > best_wait:
                    override_action, best_dist, best_wait = candidate_action, dist, wait
            # STRICT DISTANCE: definitively closer than the previous best
            elif dist < best_dist:
                override_action, best_dist, best_wait = candidate_action, dist, wait

        return override_action

    def emergency_in_range(self):
        """True if any approach has an EV inside the detection range (used to
        interrupt a running green early)."""
        for lane_id in self.incoming_lanes:
            has_emg, dist, _ = self.get_emergency_details(lane_id)
            if has_emg and dist < EMG_DETECTION_RANGE:
                return True
        return False

    def emergency_present_in_phase(self, phase):
        """True while an EV still occupies any lane served by `phase` (used to
        hold a green until the ambulance clears)."""
        for lane_id in PHASE_LANES[phase]:
            vehs = self.conn.lane.getLastStepVehicleIDs(lane_id)
            if any(self.conn.vehicle.getVehicleClass(v) == "emergency" for v in vehs):
                return True
        return False

    # ------------------------------------------------------------------
    # Signal control helpers
    # These drive the traffic light through the shared keep-or-switch and
    # preemption sequences. Each caller passes an `advance` callback that runs
    # one simulation step plus that caller's own bookkeeping (reward stepping,
    # wait accumulation, dashboard sampling, ...), so the control flow lives
    # here once while the measurement stays with the caller.
    # ------------------------------------------------------------------

    def switch_to_phase(self, target_phase, current_phase, advance):
        """Run a yellow clearance (only if the phase actually changes) and move
        to `target_phase`. Returns the new current phase."""
        if target_phase != current_phase:
            self.conn.trafficlight.setPhase(TLS_ID, (current_phase * 2) + 1)
            for _ in range(YELLOW_STEPS):
                advance()
        return target_phase

    def run_green(self, phase, advance, intercept=False):
        """Set `phase` green and advance GREEN_STEPS. When `intercept` is True,
        break early if an EV enters range (training-time interruption)."""
        self.conn.trafficlight.setPhase(TLS_ID, phase * 2)
        for _ in range(GREEN_STEPS):
            if intercept and self.emergency_in_range():
                break
            advance()

    def preempt_emergency(self, override_action, current_phase, advance, within_budget):
        """Switch to the EV's phase, hold green until it clears, then run a
        clearance buffer. `within_budget` returns True while steps remain.
        Returns the new current phase."""
        current_phase = self.switch_to_phase(override_action, current_phase, advance)
        self.conn.trafficlight.setPhase(TLS_ID, current_phase * 2)

        # Hold green only until the ambulance on THIS direction clears.
        while within_budget() and self.emergency_present_in_phase(current_phase):
            advance()

        # Safety buffer for full junction clearing
        for _ in range(EMG_CLEAR_BUFFER_STEPS):
            advance()

        return current_phase
