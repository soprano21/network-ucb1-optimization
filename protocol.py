"""Simulation d'un protocole d'accès aléatoire à créneaux avec transmission multi-copies.

Modèle
------
- N équipements, S créneaux (slots) par trame.
- Un équipement "actif" envoie 1 paquet en k copies placées dans k créneaux
  distincts, choisis uniformément au hasard.
- Un paquet est livré si au moins une de ses copies se trouve seule dans un
  créneau.

Modes de trafic (``arrivals``)
------------------------------
- ``"retransmit"`` : un équipement reste actif tant que son paquet n'est pas
  livré (retransmission). À chaque trame, un équipement inactif devient actif
  avec probabilité q = 1 - e^{-λ} (arrivées de Poisson(λ) par trame, plafonné
  à 1 paquet).
- ``"per_frame"`` : à chaque trame, chaque équipement est actif avec
  probabilité q = 1 - e^{-λ} (paquets neufs, sans retransmission).
- ``"total"`` : chaque équipement a Poisson(λ) paquets à envoyer sur toute la
  simulation ; il en envoie 1 par trame jusqu'à épuisement (modèle d'origine
  de ``main_original.py``).

Récompense par (équipement, trame) où l'équipement a envoyé un paquet
---------------------------------------------------------------------
- exactement 1 copie seule dans un créneau -> R_SUCCESS   (0.9)
- plusieurs copies seules dans des créneaux -> R_REDUNDANT (0.4)
- aucune copie seule (collision totale)     -> R_COLLISION (0.1)
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

# Récompenses par défaut (configurables)
R_SUCCESS = 0.9    # exactement 1 copie reçue seule (succès efficace)
R_REDUNDANT = 0.4  # plusieurs copies reçues seules (redondance)
R_COLLISION = 0.1  # collision totale (rien reçu)

DEFAULT_REWARDS = (R_SUCCESS, R_REDUNDANT, R_COLLISION)


def poisson(lam: float, rng: random.Random) -> int:
    """Tire un Poisson(λ) (algorithme de Knuth, suffisant pour λ < 30)."""
    if lam <= 0:
        return 0
    threshold = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        k += 1
        p *= rng.random()
        if p <= threshold:
            return k - 1


@dataclass(frozen=True)
class Packet:
    """Un paquet envoyé par un équipement."""
    device: int

    def __repr__(self) -> str:
        return f"Packet(device={self.device})"


class Frame:
    """Une trame : S créneaux, chaque créneau peut contenir plusieurs paquets."""

    def __init__(self, n_slots: int):
        if n_slots < 1:
            raise ValueError("n_slots doit être >= 1")
        self.n_slots = n_slots
        self.slots: list[list[Packet]] = [[] for _ in range(n_slots)]

    def add_packet(self, packet: Packet, copies: int, rng: random.Random) -> None:
        """Place ``copies`` copies de ``packet`` dans ``copies`` créneaux
        distincts, choisis uniformément."""
        n_copies = min(copies, self.n_slots)
        for slot_id in rng.sample(range(self.n_slots), n_copies):
            self.slots[slot_id].append(packet)

    def solo_counts(self) -> dict[int, int]:
        """Nombre de copies de chaque équipement seules dans un créneau."""
        solo: dict[int, int] = {}
        for slot in self.slots:
            if len(slot) == 1:
                dev = slot[0].device
                solo[dev] = solo.get(dev, 0) + 1
        return solo

    def sent_devices(self) -> set[int]:
        """Équipements ayant envoyé au moins une copie dans la trame."""
        sent: set[int] = set()
        for slot in self.slots:
            for pkt in slot:
                sent.add(pkt.device)
        return sent

    def delivered_devices(self) -> set[int]:
        """Équipements ayant au moins une copie seule (paquet livré)."""
        return set(self.solo_counts().keys())

    def rewards(self, rewards: tuple[float, float, float] = DEFAULT_REWARDS) -> dict[int, float]:
        """Récompense par équipement pour cette trame (équipements ayant envoyé)."""
        r_success, r_redundant, r_collision = rewards
        solo = self.solo_counts()
        out: dict[int, float] = {}
        for dev in self.sent_devices():
            n_solo = solo.get(dev, 0)
            if n_solo == 1:
                out[dev] = r_success
            elif n_solo >= 2:
                out[dev] = r_redundant
            else:
                out[dev] = r_collision
        return out

    def __str__(self) -> str:
        lines = []
        for i, slot in enumerate(self.slots):
            content = ", ".join(repr(p) for p in slot) if slot else "-"
            lines.append(f"slot {i}: {content}")
        return "\n".join(lines)


class Network:
    """Simule le protocole sur plusieurs trames."""

    def __init__(self, n_devices: int, n_slots: int, seed: int | None = None):
        if n_devices < 1:
            raise ValueError("n_devices doit être >= 1")
        self.n_devices = n_devices
        self.n_slots = n_slots
        self.rng = random.Random(seed)

    def run(self, k: int, n_frames: int, lam: float,
            rewards: tuple[float, float, float] = DEFAULT_REWARDS,
            arrivals: str = "retransmit",
            burn_in: int = 0) -> float:
        """Lance la simulation et renvoie le gain moyen.

        Gain moyen = récompense moyenne sur les paires (équipement, trame) où
        l'équipement a envoyé un paquet. Les ``burn_in`` premières trames sont
        ignorées (utile pour atteindre le régime stationnaire en mode
        ``"retransmit"``).
        """
        if k < 1:
            raise ValueError("k doit être >= 1")
        if arrivals not in ("retransmit", "per_frame", "total"):
            raise ValueError(f"mode de trafic inconnu : {arrivals}")
        q = 1.0 - math.exp(-lam)

        if arrivals == "total":
            pending = {dev: poisson(lam, self.rng) for dev in range(self.n_devices)}
            active = {dev: pending[dev] > 0 for dev in range(self.n_devices)}
        elif arrivals == "retransmit":
            active = {dev: self.rng.random() < q for dev in range(self.n_devices)}
        else:  # per_frame
            active = None

        total_reward = 0.0
        n_sent = 0
        for frame_idx in range(n_frames):
            frame = Frame(self.n_slots)
            if arrivals == "per_frame":
                for dev in range(self.n_devices):
                    if self.rng.random() < q:
                        frame.add_packet(Packet(dev), k, self.rng)
            else:
                for dev in range(self.n_devices):
                    if active[dev]:
                        frame.add_packet(Packet(dev), k, self.rng)

            frame_rewards = frame.rewards(rewards)
            if frame_idx >= burn_in:
                total_reward += sum(frame_rewards.values())
                n_sent += len(frame_rewards)

            # Mise à jour de l'état actif
            if arrivals == "retransmit":
                delivered = frame.delivered_devices()
                for dev in range(self.n_devices):
                    if active[dev]:
                        if dev in delivered:
                            active[dev] = False
                    elif self.rng.random() < q:
                        active[dev] = True
            elif arrivals == "total":
                for dev in range(self.n_devices):
                    if active[dev]:
                        pending[dev] -= 1
                        if pending[dev] == 0:
                            active[dev] = False

        return total_reward / n_sent if n_sent else 0.0
