from random import uniform
from collections import defaultdict
import numpy
import random, string, math
import matplotlib.pyplot as plt

# --- Project Constants (from main.py) ---
SLOTS_COUNT = 10
RECEIVED_REWARD = 0.9
MULTIPLE_REWARD = 0.4
COLLISION_REWARD = 0.1

class Packet:
    def __init__(self, Id, content):
        self.Id = Id
        self.content = ''.join(random.choice(string.ascii_letters))

class Frame:
    def __init__(self):
        self.slots = [[] for i in range(SLOTS_COUNT)]

    def addPacket(self, packet, pckt_copies):
        for i in range(0, pckt_copies):
            slotID = int(uniform(0, SLOTS_COUNT))
            while (packet in self.slots[slotID]):
                slotID = int(uniform(0, SLOTS_COUNT))
            self.slots[slotID].append(packet)

    def rewardAssign(self):
        equipementRewards = defaultdict(float)
        first_packets_known = []
        newSlots = [[] for _ in range(SLOTS_COUNT)]

        for i in range(SLOTS_COUNT):
            if len(self.slots[i]) == 1:
                packet = self.slots[i][0]
                if packet not in first_packets_known:
                    equipementRewards[packet.Id] = RECEIVED_REWARD
                    self.slots[i].remove(packet)
                    newSlots[i].append(packet)
        
        i = 0
        while i < len(self.slots):
            if len(self.slots[i]) == 1:
                packet = self.slots[i][0]
                equipementRewards[packet.Id] = COLLISION_REWARD
                newSlots[i].append(packet)
                for j in range(len(self.slots)):
                    if packet in self.slots[j]:
                        self.slots[j].remove(packet)
                        i=0
            i += 1
        self.slots = newSlots
        return equipementRewards

def poisson_distribution(equipment_count, lam):
    return {e: numpy.random.poisson(lam) for e in range(equipment_count)}

def simulation(k, equipments_count, frame_count, lmbd):
    pckt_statut = defaultdict(bool)
    rewards = []
    nbPackets = poisson_distribution(equipments_count, lmbd)

    for i in range(frame_count):
        frame = Frame()
        for equip in range(equipments_count):
            if nbPackets[equip] != 0:
                frame.addPacket(Packet(equip, equip), k)
                nbPackets[equip] -= 1
                pckt_statut[equip] = True
        
        reward_map = frame.rewardAssign()
        for equip in range(equipments_count):
            if pckt_statut[equip] and equip not in reward_map:
                rewards.append(MULTIPLE_REWARD)
        
        for r in reward_map.values():
            rewards.append(r)
            
    return sum(rewards) / len(rewards) if rewards else 0

def ucb1_best_k(equipments_count, frame_count, lmbd):
    # Simple UCB1 to find best k among [2, 3, 4]
    k_values = [2, 3, 4]
    counts = {k: 0 for k in k_values}
    values = {k: 0.0 for k in k_values}
    
    for i in range(1, 101): # 100 trials to find best k
        chosen_k = None
        for k in k_values:
            if counts[k] == 0:
                chosen_k = k
                break
        if chosen_k is None:
            ucb_values = {k: values[k] + math.sqrt(2 * math.log(i) / counts[k]) for k in k_values}
            chosen_k = max(ucb_values, key=ucb_values.get)
        
        reward = simulation(chosen_k, equipments_count, frame_count, lmbd)
        counts[chosen_k] += 1
        values[chosen_k] += (reward - values[chosen_k]) / counts[chosen_k]
        
    return max(values, key=values.get)

def generate_lambda_plot():
    print("Generating Lambda plot...")
    T = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0]
    R = []
    for l in T:
        # USE FIXED K=2 to show the problem (saturation) as discussed
        best_k = 2 
        # Average over 50 simulations for smoothness
        avg_gain = sum(simulation(best_k, 10, 6, l) for _ in range(50)) / 50
        R.append(avg_gain)
    
    plt.figure(figsize=(10, 6))
    plt.plot(T, R, marker='o', linestyle='-', color='b')
    plt.title('Average Gain vs Traffic Intensity (Lambda)\n(Equip=10, Frames=6, k=2 FIXED)')
    plt.xlabel('Lambda (Intensity)')
    plt.ylabel('Average Gain')
    plt.grid(True)
    plt.savefig('gain_lambda_recreated.png')
    print("Saved gain_lambda_recreated.png")

def generate_equip_plot():
    print("Generating Equipment plot...")
    T = list(range(5, 21)) # 5 to 20 equipments
    R = []
    for n in T:
        # Use fixed k=2 as per original filename (6_6_2)
        avg_gain = sum(simulation(2, n, 6, 2) for _ in range(50)) / 50
        R.append(avg_gain)
    
    plt.figure(figsize=(10, 6))
    plt.plot(T, R, marker='s', linestyle='-', color='r')
    plt.title('Average Gain vs Number of Equipments\n(Frames=6, Lambda=2, k=2)')
    plt.xlabel('Number of Equipments')
    plt.ylabel('Average Gain')
    plt.grid(True)
    plt.savefig('gain_nbr_equ_recreated.png')
    print("Saved gain_nbr_equ_recreated.png")

if __name__ == "__main__":
    generate_lambda_plot()
    generate_equip_plot()
