import random

def generate_random_training_demand(filename="train_demand.rou.xml", total_steps=3600):
    """
    Generates a randomized flow for all directions with fixed XML formatting.
    This directly addresses Objective 2 and the 'Empty Road Problem'[cite: 10, 24].
    """
    # RANDOMIZE DENSITY: Forces the agent to judge by queue length [cite: 14, 47]
    global_prob = random.uniform(0.02, 0.13) 

    with open(filename, "w") as f:
        f.write('<routes>\n')

                # 1. MIXED TRAFFIC DISTRIBUTION
        # We define the full attributes here so they are only defined ONCE.
        f.write('    <vTypeDistribution id="mixed_traffic">\n')
        
        # Define 'car' inside the distribution
        f.write('        <vType id="car" vClass="passenger" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89" guiShape="passenger" probability="0.95"/>\n')
        
        # Define 'emergency' inside the distribution
        f.write('        <vType id="emergency" vClass="emergency" accel="3.5" decel="5.0" length="6" color="red" guiShape="emergency" maxSpeed="13.89" probability="0.05">\n')
        #f.write('            <param key="has.bluelight.device" value="true"/>\n')
        f.write('        </vType>\n')
        
        f.write('    </vTypeDistribution>\n\n')

        # 3. ROUTE DEFINITIONS [cite: 37]
        f.write('    <route id="RT_N_S" edges="E5 -E6"/>\n')
        f.write('    <route id="RT_S_N" edges="E6 -E5"/>\n')
        f.write('    <route id="RT_E_W" edges="E4 E3"/>\n')
        f.write('    <route id="RT_W_E" edges="-E3 -E4"/>\n\n')
        
        # 4. RANDOMIZED FLOWS
        # Every direction spawns vehicles based on the randomized probability [cite: 45]
        directions = [("f_N", "RT_N_S"), ("f_S", "RT_S_N"), ("f_E", "RT_E_W"), ("f_W", "RT_W_E")]
        for flow_id, route_id in directions:
            f.write(f'    <flow id="{flow_id}" type="mixed_traffic" route="{route_id}" begin="0" end="{total_steps}" probability="{global_prob:.3f}" departLane="random"/>\n')

        f.write('</routes>\n')

if __name__ == "__main__":
    generate_random_training_demand()