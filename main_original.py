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
    #on affecte un ok a la case de l'equipement dans le reward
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


def ucb1(equipments_count, frame_count, lmbd):
  #Renvoie le nombre de copie qu'un équipement envoie par trame

  cycles = 1000
  k_values = [2, 3, 4]
  rewards = defaultdict(list)
  res = dict()

  for i in range(cycles):
    for k in k_values:
      rewards[k].append(simulation(k, equipments_count, frame_count, lmbd))

  for k in k_values:
    res[k] = sum(rewards[k]) / cycles + math.sqrt(2 * (math.log(cycles*2, math.e) / cycles))
  return max(res, key=res.get)

################################################################################
''' main '''

if __name__ == "__main__":

    # Input pour le nbr d equipment
    equipments_count = -1
    while equipments_count < 5 or equipments_count > 20:
        try:
            equipments_count = input("Enter how many equipements are there : ")
            if not equipments_count:
                equipments_count = 10
            else:
                equipments_count = int(equipments_count)
        except ValueError:
            print("Error: must be in [1,20]")
    # Input pour le nbr de trames
    frame_count = int(input("Enter how many frame : "))

    # Input pour le nbr de packets a envoyé par l'equipment
    pckt_copies = -1
    while pckt_copies < 0:
        try:
            pckt_copies = int(input("Enter the number of packets each equipment will send: "))
        except ValueError:
            print("Error: must be (> 0)")

    # Input pour lambda
    lmbd = -1
    while lmbd <= 0:
        try:
            lmbd = input("Enter the lambda value: ")
            if not lmbd:
                lmbd = 1.0
            else:
                lmbd = float(lmbd)
        except ValueError:
            print("Error: must be (> 0)")
# Test
    print("gain moyen avec",pckt_copies,"copies", simulation(pckt_copies, equipments_count, frame_count, lmbd))
# Test UCB1
    ucb = ucb1(equipments_count, frame_count, lmbd)
    print("gain moyen vec la strategie",simulation(ucb, equipments_count, frame_count, lmbd))



"""
    T=[0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10]
    R=[]
    i=0
    for i in range(len(T)):
        ucb = ucb1(10, 6, T[i])
        a=simulation(ucb, 10, 6, T[i])
        R.append(a)
    plt.plot(T,R)
    plt.xlabel("valeurs pour l'intensité lambda")
    plt.ylabel("Gain moyen")
    plt.legend()
    plt.show()
"""
