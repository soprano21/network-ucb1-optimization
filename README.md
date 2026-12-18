# Network Protocol Optimization using UCB1 Algorithm

## 🚀 Overview
This project implements a simulation of a network protocol designed to optimize packet transmission in a shared medium. The core challenge is to find the optimal number of packet copies to send in order to maximize the probability of successful delivery while minimizing collisions.

To solve this, the project implements the **UCB1 (Upper Confidence Bound)** algorithm, a sophisticated approach from the **Multi-Armed Bandit** problem framework.

## 🛠️ Technical Highlights
- **UCB1 Algorithm:** Implemented a decision-making strategy that balances *exploration* (testing different copy counts) and *exploitation* (using the best-performing count) to maximize the average reward.
- **Traffic Modeling:** Used a **Poisson Distribution** to simulate the random arrival of packets from multiple network equipments.
- **Collision Simulation:** Developed a frame-and-slot system to model how packets interact in a network medium, assigning rewards based on successful delivery vs. collisions.
- **Performance Analysis:** Integrated **Matplotlib** to visualize the relationship between traffic intensity ($\lambda$) and the average gain achieved by the UCB1 strategy.

## 💻 Technologies Used
- **Language:** Python 3
- **Libraries:** 
  - `NumPy`: For Poisson distribution and numerical operations.
  - `Matplotlib`: For data visualization and performance curves.
  - `Collections`: For efficient data tracking via `defaultdict`.

## 📊 How it Works
1. **Simulation:** Each network equipment sends $k$ copies of a packet.
2. **Reward System:**
   - **Unique Reception:** High reward (Success).
   - **Collision:** Low reward.
   - **No Reception:** Zero reward.
3. **Optimization:** The UCB1 algorithm iteratively tests different values of $k$ and calculates the upper confidence bound to converge toward the optimal transmission strategy.

## 🛠️ How to Run
### Prerequisites
- Python 3.x
- NumPy
- Matplotlib

### Execution
```bash
python main.py
```
The script will prompt you for the number of equipments, frames, and the $\lambda$ value for the Poisson distribution.
