# Autonomous Robot Path Planner Simulation

An interactive 2D grid-world simulation showcasing autonomous robot navigation and motion planning. The system generates a randomized occupancy grid representing the environment, plans an optimal path from a dynamic starting point to a goal location, and provides a premium visualization of the graph search progress, planned path vector, and robot traversal.

---

## 🛠️ Theoretical Navigation Concepts

### 1. Occupancy Grid Representation
The environment is modeled as a 2D **Binary Occupancy Grid** $\mathcal{M}$ of size $H \times W$.
- $\mathcal{M}_{i, j} = 0$: Represents **free space** (passable cell).
- $\mathcal{M}_{i, j} = 1$: Represents a **static obstacle** (impassable block).

### 2. A* Pathfinding Cost Function
The search engine utilizes the classic A* (A-Star) algorithm to find the mathematically optimal path. A* minimizes the total estimated path cost $f(n)$ for each node $n$ in the grid-world graph:

$$f(n) = g(n) + h(n)$$

Where:
- $g(n)$: The exact accumulated cost to travel from the starting node to the current node $n$.
- $h(n)$: The heuristic cost estimate to reach the destination goal from the current node $n$.

### 3. Motion Heuristics & Distance Metric Math
To estimate the distance to the goal, three heuristic distance metrics are supported:

#### A. Euclidean Distance
Calculates the straight-line distance. Used for free-angle or unconstrained movement.

$$h(n) = \sqrt{(x_n - x_{\text{goal}})^2 + (y_n - y_{\text{goal}})^2}$$

#### B. Manhattan Distance (L1 Norm)
Calculates distance restricting motion to 4 orthogonal directions (up, down, left, right).

$$h(n) = |x_n - x_{\text{goal}}| + |y_n - y_{\text{goal}}|$$

#### C. Octile Distance
The mathematically correct heuristic for 8-connected grid motion where diagonal moves are permitted and cost $\sqrt{2} \approx 1.414$, while orthogonal moves cost $1.0$.

$$h(n) = D \cdot (|dx| + |dy|) + (D_2 - 2 \cdot D) \cdot \min(|dx|, |dy|)$$

Where:
- $dx = |x_n - x_{\text{goal}}|$, $dy = |y_n - y_{\text{goal}}|$
- $D = 1.0$ (orthogonal step cost)
- $D_2 = \sqrt{2}$ (diagonal step cost)

### 4. Obstacle Collision Avoidance & Corner Cutting
In an 8-connected configuration, diagonal movement between two diagonal obstacles sharing a corner is physically dangerous. The planner enforces collision avoidance by blocking diagonal transitions when either of the shared corner cells is an obstacle.

---

## 📂 File Architecture

The repository contains the following modules:
1. `requirements.txt`: Project dependencies (`numpy`, `matplotlib`).
2. `planner_engine.py`: A* search engine module with flexible parameters.
3. `simulate_navigation.py`: Simulation runner script, grid generator, and matplotlib animation player.
4. `README.md`: System documentation.

---

## 🚀 Getting Started

### Installation
Ensure Python 3.8+ is installed. Clone the repository and install the dependencies:

```bash
pip install -r requirements.txt
```

### Execution
Run the main navigation simulation using:

```bash
python simulate_navigation.py
```

### Visualizer Features
- **Explored Frontier**: An indigo wavefront showing the expanding set of states popped from the open set.
- **Path Vector**: A glowing cyan line tracing the optimal route from start to target.
- **Robot Marker**: A yellow triangle that dynamically shifts orientation matching its heading vector.
