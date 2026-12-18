from random import uniform
from collections import defaultdict
import numpy
import random, string, math
import matplotlib.pyplot as plt

################################################################################
''' Variables '''

SLOTS_COUNT = 10
RECEIVED_REWARD = 0.9
MULTIPLE_REWARD = 0.4
COLLISION_REWARD = 0.1

################################################################################
''' Classes '''

class Packet:
  def __init__(self, Id, content):
    self.Id = Id
    # Attributing a random caracter as a value for the packet
    self.content = ''.join(random.choice(string.ascii_letters))

  def __str__(self):
    return "packet: "+str(self.Id)+", Message: "+str(self.content)


class Frame:
  """A frame is a set of sloat"""
  def __init__(self):
    self.slots = [[] for i in range(SLOTS_COUNT)]

  def addPacket(self, packet, pckt_copies):
    #on ajoute les pckt_copies d'un packet dans les differents slots de la trame sans repetitions
    #loi uniforme
    for i in range(0, pckt_copies):
        slotID = int(uniform(0, SLOTS_COUNT))
        while (packet in self.slots[slotID]):
          slotID = int(uniform(0, SLOTS_COUNT))  # Get randomly a slot index
        self.slots[slotID].append(packet)

  def __str__(self):
    s = ""
    for i in range(SLOTS_COUNT):
      s += str(i) + " : { "
      for j in self.slots[i].packets:
        s += f"{j} "
      s += "}\n"
    return s

  def rewardAssign(self):
    #Calcule la reward pour l'iteration
    equipementRewards = defaultdict(float)
    first_packets_known = []
    newSlots = list()

    for i in range(0, SLOTS_COUNT):
      newSlots.append(list())

    #pour chaque slot si le packet contenu est unique et n'est pas dupliqué
    #on affecte un ok a la case de l'equipement dans la reward
    for i in range(SLOTS_COUNT):
      if len(self.slots[i]) == 1:
        packet = self.slots[i][0]
        if packet not in first_packets_known:
          equipementRewards[packet.Id] = RECEIVED_REWARD
          self.slots[i].remove(packet)
          newSlots[i].append(packet)
    i = 0
    while i != len(self.slots):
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

################################################################################
''' Fonctions '''

def poisson_distribution(equipment_count, lam):
    #pour chaque equipement on envoie k copie
  #d'un paquet et on decremente le nbr de paquets et on obtient la recompense
  pckt_copies = dict()

  for e in range(equipment_count):
    pckt_copies[e] = numpy.random.poisson(lam)
  return pckt_copies

def simulation(k, equipments_count, frame_count, lmbd):
  pckt_statut = defaultdict(bool)  #true if sent
  rewards = list()

  nbPackets = poisson_distribution(equipments_count, lmbd)


  for i in range(frame_count):
    frame = Frame()
    for equip in range(equipments_count):
      if nbPackets[equip] != 0:
        frame.addPacket(Packet(equip, equip), k)
        nbPackets[equip] -= 1
        pckt_statut[equip] = True

    reward = frame.rewardAssign()

    for equip in range(equipments_count):
      if pckt_statut[equip] and equip not in reward:
        reward[equip] = MULTIPLE_REWARD

    for reward in reward.values():
      rewards.append(reward)

  if (sum(rewards) == 0):
      return 0
  else:
      return sum(rewards) / len(rewards)


def ucb1_sequential(equipments_count, frame_count, lmbd, cycles=1000):
    """Sequential implementation of UCB1 for better convergence tracking."""
    k_values = [2, 3, 4]
    counts = {k: 0 for k in k_values}
    values = {k: 0.0 for k in k_values}
    history = []

    for i in range(1, cycles + 1):
        # Ensure each k is tried at least once
        chosen_k = None
        for k in k_values:
            if counts[k] == 0:
                chosen_k = k
                break
        
        if chosen_k is None:
            # UCB1 Formula: Average Reward + Confidence Bound
            ucb_values = {k: values[k] + math.sqrt(2 * math.log(i) / counts[k]) for k in k_values}
            chosen_k = max(ucb_values, key=ucb_values.get)
        
        reward = simulation(chosen_k, equipments_count, frame_count, lmbd)
        counts[chosen_k] += 1
        values[chosen_k] += (reward - values[chosen_k]) / counts[chosen_k]
        history.append(sum(values.values()) / len(values)) # Track average performance
    
    return max(values, key=values.get), history

def epsilon_greedy(equipments_count, frame_count, lmbd, cycles=1000, epsilon=0.1):
    """Sequential implementation of Epsilon-Greedy."""
    k_values = [2, 3, 4]
    counts = {k: 0 for k in k_values}
    values = {k: 0.0 for k in k_values}
    history = []

    for i in range(1, cycles + 1):
        if random.random() < epsilon:
            chosen_k = random.choice(k_values)
        else:
            chosen_k = max(values, key=values.get)
            
        reward = simulation(chosen_k, equipments_count, frame_count, lmbd)
        counts[chosen_k] += 1
        values[chosen_k] += (reward - values[chosen_k]) / counts[chosen_k]
        history.append(sum(values.values()) / len(values))
    
    return max(values, key=values.get), history

def compare_and_plot(equipments_count, frame_count, lmbd):
    cycles = 1000
    print(f"Running comparison over {cycles} cycles...")
    
    best_ucb, hist_ucb = ucb1_sequential(equipments_count, frame_count, lmbd, cycles)
    best_eg, hist_eg = epsilon_greedy(equipments_count, frame_count, lmbd, cycles)
    
    plt.figure(figsize=(10, 6))
    plt.plot(hist_ucb, label=f'UCB1 (Best k={best_ucb})')
    plt.plot(hist_eg, label=f'Epsilon-Greedy (Best k={best_eg})')
    plt.title(f'Convergence Comparison: UCB1 vs Epsilon-Greedy\n(Equip={equipments_count}, Frames={frame_count}, Lambda={lmbd})')
    plt.xlabel('Cycles')
    plt.ylabel('Average Reward')
    plt.legend()
    plt.grid(True)
    plt.savefig('convergence_comparison.png')
    print("Convergence plot saved as convergence_comparison.png")
    plt.show()

################################################################################
''' main '''

if __name__ == "__main__":

    # Input pour le nbr d equipment
    equipments_count = -1
    while equipments_count < 5 or equipments_count > 20:
        try:
            user_input = input("Enter how many equipements are there : ")
            if not user_input:
                equipments_count = 10
            else:
                equipments_count = int(user_input)
        except ValueError:
            print("Error: must be in [1,20]")

    # Input pour le nbr de trames
    try:
        user_input = input("Enter how many frame : ")
        frame_count = int(user_input) if user_input else 6
    except ValueError:
        print("Error: must be an integer. Using default: 6")
        frame_count = 6

    # Input pour le nbr de packets a envoyé par l'equipment
    pckt_copies = -1
    while pckt_copies < 0:
        try:
            user_input = input("Enter the number of packets each equipment will send: ")
            if not user_input:
                pckt_copies = 3
            else:
                pckt_copies = int(user_input)
        except ValueError:
            print("Error: must be (> 0)")

    # Input pour lambda
    lmbd = -1
    while lmbd <= 0:
        try:
            user_input = input("Enter the lambda value: ")
            if not user_input:
                lmbd = 1.0
            else:
                lmbd = float(user_input)
        except ValueError:
            print("Error: must be (> 0)")

    # Launch comparison
    compare_and_plot(equipments_count, frame_count, lmbd)
