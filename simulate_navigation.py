"""
Simulation and Navigation Module.

This script generates a random 2D grid with static obstacles, triggers the
A* path planner, and visualizes the navigation process using a premium
matplotlib animation.
"""

import sys
import time
from typing import List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap

# Import A* path planner from planner_engine.py
from planner_engine import astar_search, Coordinate


def generate_random_grid(rows: int, cols: int, obstacle_density: float) -> np.ndarray:
    """
    Generate a 2D binary grid where obstacles are randomly placed based on density.

    Args:
        rows (int): Number of rows.
        cols (int): Number of columns.
        obstacle_density (float): Fraction of cells that should be obstacles.

    Returns:
        np.ndarray: Binary 2D grid.
    """
    grid = np.zeros((rows, cols), dtype=np.int32)
    for r in range(rows):
        for c in range(cols):
            if np.random.rand() < obstacle_density:
                grid[r, c] = 1
    return grid


def select_valid_endpoints(grid: np.ndarray) -> Tuple[Optional[Coordinate], Optional[Coordinate]]:
    """
    Select distinct start and goal coordinates located on free space (value 0).
    Ideally, they should be separated by a minimum distance.

    Args:
        grid (np.ndarray): Binary occupancy grid.

    Returns:
        Tuple[Coordinate, Coordinate]: Start and goal coordinate tuples.
    """
    rows, cols = grid.shape
    free_cells = [(r, c) for r in range(rows) for c in range(cols) if grid[r, c] == 0]

    if len(free_cells) < 2:
        return None, None

    # Try to find start and goal that are reasonably far apart (Manhattan distance > grid size / 3)
    min_dist = (rows + cols) // 3
    for _ in range(200):
        start = free_cells[np.random.choice(len(free_cells))]
        goal = free_cells[np.random.choice(len(free_cells))]
        if start != goal:
            dist = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
            if dist >= min_dist:
                return start, goal

    # Fallback to any distinct free cells
    import random
    start, goal = random.sample(free_cells, 2)
    return start, goal


def create_solvable_scenario(
    rows: int,
    cols: int,
    obstacle_density: float,
    heuristic: str,
    allow_diagonal: bool
) -> Tuple[np.ndarray, Coordinate, Coordinate, List[Coordinate], List[Coordinate]]:
    """
    Generate a randomized grid and endpoints, ensuring a valid path exists.

    Args:
        rows (int): Grid row count.
        cols (int): Grid column count.
        obstacle_density (float): Density of static obstacles.
        heuristic (str): A* heuristic function selection.
        allow_diagonal (bool): Whether 8-connected movement is allowed.

    Returns:
        Tuple: (grid, start, goal, path, explored)
    """
    max_attempts = 100
    for attempt in range(1, max_attempts + 1):
        grid = generate_random_grid(rows, cols, obstacle_density)
        start, goal = select_valid_endpoints(grid)
        if start is None or goal is None:
            continue

        # Check path feasibility
        path, explored = astar_search(
            grid, start, goal,
            heuristic=heuristic,
            allow_diagonal=allow_diagonal,
            allow_corner_cutting=False
        )

        if path is not None:
            print(f"[Success] Found solvable layout on attempt {attempt}.")
            return grid, start, goal, path, explored

    raise RuntimeError(f"Failed to generate solvable grid after {max_attempts} attempts.")


def main():
    # Simulation Parameters
    grid_rows = 20
    grid_cols = 20
    obstacle_density = 0.25  # 25% of the grid will be obstacles
    heuristic_type = "octile"  # Options: 'euclidean', 'manhattan', 'octile'
    allow_diagonal = True

    print("Initializing Autonomous Path-Planning Simulation Environment...")
    print(f"Grid Size: {grid_rows}x{grid_cols}")
    print(f"Obstacle Density: {obstacle_density * 100:.1f}%")
    print(f"Motion Model: {'8-connected' if allow_diagonal else '4-connected'}")
    print(f"Heuristic Function: {heuristic_type.capitalize()}")

    # Generate a solvable grid
    try:
        grid, start, goal, path, explored = create_solvable_scenario(
            grid_rows, grid_cols, obstacle_density, heuristic_type, allow_diagonal
        )
    except RuntimeError as e:
        print(f"[Error] {e}")
        sys.exit(1)

    print(f"Optimal path calculated successfully!")
    print(f"Path Length: {len(path)} nodes")
    print(f"Total Nodes Explored: {len(explored)} (exploration factor: {len(explored)/(grid_rows*grid_cols)*100:.1f}%)")
    print(f"Path Coordinate List: {path}")

    # Set up matplotlib visualization window with a premium dark theme
    plt.rcParams['figure.facecolor'] = '#121212'
    plt.rcParams['axes.facecolor'] = '#1e1e1e'
    plt.rcParams['text.color'] = '#e0e0e0'
    plt.rcParams['xtick.color'] = '#777777'
    plt.rcParams['ytick.color'] = '#777777'

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.canvas.manager.set_window_title("Autonomous Robot Navigation - A* Path Planner")

    # Define custom ListedColormap: 0 -> Dark Charcoal, 1 -> Deep Burgundy (obstacles)
    cmap = ListedColormap(['#1e1e1e', '#e74c3c'])

    # Show grid
    ax.imshow(grid, cmap=cmap, origin='upper')

    # Grid boundaries
    ax.set_xticks(np.arange(-0.5, grid_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid_rows, 1), minor=True)
    ax.grid(which='minor', color='#2c2c2c', linestyle='-', linewidth=0.5)
    ax.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)

    # Plot start and goal
    ax.plot(start[1], start[0], 'o', color='#00ffcc', markersize=10, markeredgecolor='#ffffff', label='Robot Start')
    ax.plot(goal[1], goal[0], '*', color='#ff3366', markersize=14, markeredgecolor='#ffffff', label='Target Goal')

    # Setup animation plots
    # Explored set (purple/blue translucent squares)
    explored_scatter = ax.scatter([], [], color='#a855f7', alpha=0.35, s=120, marker='s', label='Explored State Space')
    # Path line (glowing neon cyan)
    path_line, = ax.plot([], [], color='#00e5ff', linewidth=3.5, label='Optimal Path')
    # Robot marker (glowing yellow triangle)
    robot_marker, = ax.plot([], [], 'o', color='#ffeb3b', markersize=10, markeredgecolor='#ffffff', label='Active Robot')

    ax.legend(loc='upper right', bbox_to_anchor=(1.0, -0.02), ncol=4, framealpha=0.1, facecolor='#121212', edgecolor='#2c2c2c')

    # Title text handles status
    title_text = ax.text(0.5, 1.04, "", transform=ax.transAxes, ha="center", fontsize=12, fontweight='bold')

    # Prep Animation Frames
    # Phase 1: Exploration. Group cells so it animates efficiently.
    nodes_per_frame = max(1, len(explored) // 35)  # target roughly 35 frames for exploration
    explored_frames = [explored[:i] for i in range(0, len(explored) + 1, nodes_per_frame)]
    if len(explored_frames) == 0 or explored_frames[-1] != explored:
        explored_frames.append(explored)

    # Phase 2: Drawing path. Step by step.
    path_frames = [path[:i] for i in range(1, len(path) + 1)]

    # Phase 3: Robot traversing path.
    robot_frames = path

    N_exp = len(explored_frames)
    N_path = len(path_frames)
    N_rob = len(robot_frames)
    total_frames = N_exp + N_path + N_rob + 15  # add 15 frames pause at the end

    def update(frame_idx):
        if frame_idx < N_exp:
            # Phase 1: Show node exploration wavefront
            current_explored = explored_frames[frame_idx]
            if current_explored:
                offsets = np.array([[c, r] for r, c in current_explored])
                explored_scatter.set_offsets(offsets)
            else:
                explored_scatter.set_offsets(np.empty((0, 2)))
            path_line.set_data([], [])
            robot_marker.set_data([], [])
            title_text.set_text(f"Status: Searching Graph... [Explored: {len(current_explored)} Nodes]")

        elif frame_idx < N_exp + N_path:
            # Phase 2: Trace optimal path back
            # Lock explored nodes to full set
            offsets = np.array([[c, r] for r, c in explored])
            explored_scatter.set_offsets(offsets)

            path_idx = frame_idx - N_exp
            curr_path = path_frames[path_idx]
            path_x = [c for r, c in curr_path]
            path_y = [r for r, c in curr_path]
            path_line.set_data(path_x, path_y)

            robot_marker.set_data([], [])
            title_text.set_text(f"Status: Optimal Path Found! [Drawing path vector...]")

        elif frame_idx < N_exp + N_path + N_rob:
            # Phase 3: Move robot along path
            offsets = np.array([[c, r] for r, c in explored])
            explored_scatter.set_offsets(offsets)

            path_x = [c for r, c in path]
            path_y = [r for r, c in path]
            path_line.set_data(path_x, path_y)

            rob_idx = frame_idx - N_exp - N_path
            curr_pos = robot_frames[rob_idx]

            # Determine dynamic robot heading marker based on transition direction
            if rob_idx > 0:
                prev_pos = robot_frames[rob_idx - 1]
                dr = curr_pos[0] - prev_pos[0]
                dc = curr_pos[1] - prev_pos[1]
                if dr < 0 and dc == 0:
                    marker = '^'  # Move Up
                elif dr > 0 and dc == 0:
                    marker = 'v'  # Move Down
                elif dc < 0 and dr == 0:
                    marker = '<'  # Move Left
                elif dc > 0 and dr == 0:
                    marker = '>'  # Move Right
                elif dr < 0 and dc < 0:
                    marker = '4'  # Move Diagonal Up-Left (standard matplotlib triangle)
                elif dr < 0 and dc > 0:
                    marker = '3'  # Move Diagonal Up-Right
                elif dr > 0 and dc < 0:
                    marker = '1'  # Move Diagonal Down-Left
                elif dr > 0 and dc > 0:
                    marker = '2'  # Move Diagonal Down-Right
                else:
                    marker = 'o'
            else:
                marker = 'o'

            robot_marker.set_marker(marker)
            robot_marker.set_data([curr_pos[1]], [curr_pos[0]])
            title_text.set_text(f"Status: Navigating to Goal... [Step {rob_idx + 1}/{len(path)}]")

        else:
            # Final Pause Frame
            offsets = np.array([[c, r] for r, c in explored])
            explored_scatter.set_offsets(offsets)
            path_x = [c for r, c in path]
            path_y = [r for r, c in path]
            path_line.set_data(path_x, path_y)
            robot_marker.set_marker('o')
            robot_marker.set_data([goal[1]], [goal[0]])
            title_text.set_text("Status: Goal Destination Safely Reached!")

        return explored_scatter, path_line, robot_marker

    # Create the animation
    ani = animation.FuncAnimation(
        fig, update, frames=total_frames, interval=80, blit=True, repeat=True
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
