"""
Planner Engine Module.

This module provides the implementation of the A* (A-Star) search algorithm
for a 2D occupancy grid. It supports customizable heuristics (Manhattan,
Euclidean, Octile), 4-connected and 8-connected grid motion, and optional
prevention of diagonal corner-cutting through obstacles.
"""

import math
import heapq
from typing import List, Tuple, Set, Optional, Dict

# Node coordinates represented as (row, col)
Coordinate = Tuple[int, int]


def get_heuristic(p1: Coordinate, p2: Coordinate, method: str = "euclidean") -> float:
    """
    Calculate the heuristic cost estimate between two points.

    Args:
        p1 (Coordinate): The starting coordinate (row, col).
        p2 (Coordinate): The target coordinate (row, col).
        method (str): The heuristic method ('manhattan', 'euclidean', or 'octile').

    Returns:
        float: Estimated distance.
    """
    dr = abs(p1[0] - p2[0])
    dc = abs(p1[1] - p2[1])

    if method == "manhattan":
        # L1 norm, suited for 4-connected grid movement
        return float(dr + dc)
    elif method == "octile":
        # Octile distance, suited for 8-connected movement (diagonal cost = sqrt(2))
        return float((dr + dc) + (math.sqrt(2) - 2) * min(dr, dc))
    else:
        # Default to Euclidean distance (L2 norm)
        return math.sqrt(dr ** 2 + dc ** 2)


def astar_search(
    grid: List[List[int]],
    start: Coordinate,
    goal: Coordinate,
    heuristic: str = "euclidean",
    allow_diagonal: bool = True,
    allow_corner_cutting: bool = False
) -> Tuple[Optional[List[Coordinate]], List[Coordinate]]:
    """
    Find the optimal path from start to goal in a 2D binary grid using A* search.

    Args:
        grid (List[List[int]] or np.ndarray): 2D occupancy grid where:
            0 = traversable free space,
            1 = static obstacle.
        start (Coordinate): Start position as (row, col).
        goal (Coordinate): Goal position as (row, col).
        heuristic (str): Heuristic type ('euclidean', 'manhattan', 'octile').
        allow_diagonal (bool): If True, allows 8-connected movement, otherwise 4-connected.
        allow_corner_cutting (bool): If False, diagonal movement between adjacent obstacles
            sharing a corner is blocked.

    Returns:
        Tuple[Optional[List[Coordinate]], List[Coordinate]]:
            - The optimal path as an ordered list of coordinates from start to goal (inclusive),
              or None if no path exists.
            - A list of all coordinates explored (popped from the open set) in search order.
    """
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0

    # Ensure start and goal are within bounds
    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        raise ValueError(f"Start coordinate {start} is out of grid bounds.")
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
        raise ValueError(f"Goal coordinate {goal} is out of grid bounds.")

    # Ensure start and goal are not inside obstacles
    if grid[start[0]][start[1]] == 1:
        raise ValueError(f"Start coordinate {start} is inside an obstacle.")
    if grid[goal[0]][goal[1]] == 1:
        raise ValueError(f"Goal coordinate {goal} is inside an obstacle.")

    # Define possible movements and their corresponding cost offsets
    # Movement is represented as (d_row, d_col, travel_cost)
    movements = [
        (-1, 0, 1.0),  # Up
        (1, 0, 1.0),   # Down
        (0, -1, 1.0),  # Left
        (0, 1, 1.0)    # Right
    ]

    if allow_diagonal:
        movements.extend([
            (-1, -1, math.sqrt(2)),  # Up-Left
            (-1, 1, math.sqrt(2)),   # Up-Right
            (1, -1, math.sqrt(2)),   # Down-Left
            (1, 1, math.sqrt(2))     # Down-Right
        ])

    # A* initialization
    # Heap contains tuples: (f_score, counter, current_node)
    # The counter acts as a tie-breaker to prevent comparing coordinates if f_scores are equal
    tie_breaker = 0
    open_heap: List[Tuple[float, int, Coordinate]] = []
    
    g_score: Dict[Coordinate, float] = {start: 0.0}
    f_score: Dict[Coordinate, float] = {start: get_heuristic(start, goal, heuristic)}
    
    heapq.heappush(open_heap, (f_score[start], tie_breaker, start))
    
    parent: Dict[Coordinate, Coordinate] = {}
    explored_list: List[Coordinate] = []
    closed_set: Set[Coordinate] = set()

    while open_heap:
        current_f, _, current = heapq.heappop(open_heap)

        if current in closed_set:
            continue

        closed_set.add(current)
        explored_list.append(current)

        # Check if goal is reached
        if current == goal:
            # Reconstruct path
            path = []
            curr = goal
            while curr in parent:
                path.append(curr)
                curr = parent[curr]
            path.append(start)
            path.reverse()
            return path, explored_list

        r, c = current

        for dr, dc, cost in movements:
            nr, nc = r + dr, c + dc

            # Check boundary conditions
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue

            # Check if cell is an obstacle
            if grid[nr][nc] == 1:
                continue

            # Check corner cutting for diagonal moves
            if dr != 0 and dc != 0 and not allow_corner_cutting:
                # If diagonal move, check if the two orthogonal adjacent cells are obstacles
                # Example: moving from (r, c) to (r+dr, c+dc) checks (r+dr, c) and (r, c+dc)
                if grid[r + dr][c] == 1 or grid[r][c + dc] == 1:
                    continue

            # Calculate tentative g_score
            tentative_g = g_score[current] + cost

            # If node is not visited or we found a shorter path to it
            if nr_nc_coord := (nr, nc):
                if tentative_g < g_score.get(nr_nc_coord, float('inf')):
                    parent[nr_nc_coord] = current
                    g_score[nr_nc_coord] = tentative_g
                    f_score[nr_nc_coord] = tentative_g + get_heuristic(nr_nc_coord, goal, heuristic)
                    
                    tie_breaker += 1
                    heapq.heappush(open_heap, (f_score[nr_nc_coord], tie_breaker, nr_nc_coord))

    # Path not found
    return None, explored_list
