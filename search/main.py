# ========== Importing Libraries ==========

import random
import math
import heapq

# ========== Initialize Constants ========== 

COLS = 6
ROWS = 6
TOTAL_NODES = COLS * ROWS  # 36 nodes (0-35)

# ========== Helper Functions ==========

def get_coordinates(node):
    """
    Get (x, y) coordinates of a node.
    x = column, y = row
    Nodes are numbered top to bottom, left to right (column by column)
    e.g. node 8 -> column 1, row 2 -> (x=1, y=2)
    """
    x = node // ROWS  # column
    y = node % ROWS   # row
    return (x, y)

def get_node(x, y):
    """
    Get node number from (x, y) coordinates.
    """
    return x * ROWS + y

# ========== Maze Setup and Printing ==========

def setup_maze():
    """
    Randomly set up the maze:
    - Start node: random from nodes 0-11 (first two columns)
    - Goal node: random from nodes 24-35 (last two columns)
    - Barrier nodes: 4 random nodes from remaining 34 nodes
    """
    # Pick start node from first two columns (nodes 0-11)
    start = random.randint(0, 11)

    # Pick goal node from last two columns (nodes 24-35)
    goal = random.randint(24, 35)

    # Remaining nodes (excluding start and goal)
    remaining = [n for n in range(TOTAL_NODES) if n != start and n != goal]

    # Pick 4 random barrier nodes
    barriers = random.sample(remaining, 4)

    return start, goal, barriers


def print_maze(start, goal, barriers):
    """
    Print the maze in a readable grid format.
    """
    print("\n" + "=" * 40)
    print("MAZE SETUP")
    print("=" * 40)
    print(f"Start node  : {start} {get_coordinates(start)}")
    print(f"Goal node   : {goal} {get_coordinates(goal)}")
    print(f"Barrier nodes: {sorted(barriers)}")
    print()

    # Print column headers
    print("     ", end="")
    for col in range(COLS):
        print(f"  {col}  ", end="")
    print()
    print("     " + "-----" * COLS)

    # Print each row
    for row in range(ROWS):
        print(f"  {row} |", end="")
        for col in range(COLS):
            node = get_node(col, row)
            if node == start:
                label = " S   "
            elif node == goal:
                label = " G   "
            elif node in barriers:
                label = " ### "
            else:
                label = f" {node:<3} "
            print(label, end="")
        print("|")

    print("     " + "-----" * COLS)
    print()
    print("  S = Start, G = Goal, ### = Barrier")
    print("=" * 40 + "\n")


def get_neighbors(node, barriers):
    x, y = get_coordinates(node)
    neighbors = []
    
    for x_c in range(x-1, x+2):  # x-1, x, x+1
        for y_c in range(y-1, y+2):  # y-1, y, y+1
            # skip current node
            if x_c == x and y_c == y:
                continue
            
            # check bounds
            if x_c < 0 or x_c >= COLS or y_c < 0 or y_c >= ROWS:
                continue
            
            neighbor_node = get_node(x_c, y_c)
            
            # check not a barrier
            if neighbor_node in barriers:
                continue
            
            # if valid, add to neighbors
            neighbors.append(neighbor_node)
    return sorted(neighbors)

# ========== Search Algorithms ==========

def get_edge_cost(node1, node2):
    """
    Calculate edge cost between two adjacent nodes.
    - Horizontal or vertical move -> cost = 1.0
    - Diagonal move -> cost = sqrt(2) = 1.414
    """
    x1, y1 = get_coordinates(node1)
    x2, y2 = get_coordinates(node2)
    
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

# Task 2 - Implement IDDFS

def dls(node, goal, barriers, depth_limit, visited, path, nodes_explored):
    """
    Depth Limited Search - DFS with a depth limit.
    Returns (found, path, nodes_explored)
    """
    # Mark as visited and add to path
    visited.append(node)
    path.append(node)
    nodes_explored[0] += 1

    # Goal check
    if node == goal:
        return True

    # Depth limit reached
    if depth_limit == 0:
        path.pop()
        return False

    # Explore neighbors in increasing order
    for neighbor in get_neighbors(node, barriers):
        if neighbor not in visited:
            found = dls(neighbor, goal, barriers, depth_limit - 1, 
                       visited, path, nodes_explored)
            if found:
                return True

    # Backtrack
    path.pop()
    return False


def iddfs(start, goal, barriers, verbose=True):
    """
    Iterative Deepening Depth First Search.
    Runs DLS with increasing depth limits until goal is found.
    verbose=True prints results (Task 2/5), verbose=False runs silently (Task 6).
    """
    if verbose:
        print("\n--- IDDFS ---")
    
    total_nodes_explored = [0]
    
    depth = 0
    while True:
        visited = []
        path = []
        
        found = dls(start, goal, barriers, depth, visited, path, total_nodes_explored)
        
        if found:
            time = total_nodes_explored[0]
            if verbose:
                print(f"\nGoal found!")
                print(f"Depth limit   : {depth}")
                print(f"Visited nodes : {visited}")
                print(f"Final path    : {path}")
                print(f"Path length   : {len(path)}")
                print(f"Time (mins)   : {time}")
            return visited, path, time
        
        depth += 1
        
        if depth > 36:
            if verbose:
                print("No solution found!")
            return None, None, None


# Task 3 - Chebyshev Distance heuristic function

def chebyshev_distance(node, goal):
    """
    Task 3 - Chebyshev Distance heuristic.
    h(n) = max(|nx - gx|, |ny - gy|)
    """
    nx, ny = get_coordinates(node)
    gx, gy = get_coordinates(goal)
    return max(abs(nx - gx), abs(ny - gy))

# Task 6 - Implement Euclidean and Manhattan Distance heuristics

def euclidean_distance(node, goal):
    nx, ny = get_coordinates(node)
    gx, gy = get_coordinates(goal)
    return math.sqrt((nx - gx)**2 + (ny - gy)**2)

def manhattan_distance(node, goal):
    nx, ny = get_coordinates(node)
    gx, gy = get_coordinates(goal)
    return abs(nx - gx) + abs(ny - gy)

def octile_distance(node, goal):
    nx, ny = get_coordinates(node)
    gx, gy = get_coordinates(goal)
    dx = abs(nx - gx)
    dy = abs(ny - gy)
    return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)

# Task 4 - Best First Search implementation

def best_first_search(start, goal, barriers, heuristic=chebyshev_distance):
    """
    Best First Search using a given heuristic function.
    Default is Chebyshev Distance.
    """
    visited = []
    nodes_explored = 0
    frontier = []
    heapq.heappush(frontier, (heuristic(start, goal), start, [start]))

    while frontier:
        h, node, path = heapq.heappop(frontier)
        if node in visited:
            continue
        visited.append(node)
        nodes_explored += 1
        if node == goal:
            time = nodes_explored
            return visited, path, time
        for neighbor in get_neighbors(node, barriers):
            if neighbor not in visited:
                h_neighbor = heuristic(neighbor, goal)
                heapq.heappush(frontier, (h_neighbor, neighbor, path + [neighbor]))

    return None, None, None

# Task 4 - Run Best First Search and print results

def run_best_first_search(start, goal, barriers, heuristic=chebyshev_distance):
    """
    Wrapper that prints results for Task 4.
    """
    print("\n--- Best First Search ---")
    visited, path, time = best_first_search(start, goal, barriers, heuristic)

    if path:
        print(f"\nGoal found!")
        print(f"Visited nodes : {visited}")
        print(f"Final path    : {path}")
        print(f"Path length   : {len(path)}")
        print(f"Time (mins)   : {time}")
    else:
        print("No solution found!")

    return visited, path, time

# ========== Running and Analyzing Results ==========

def run_single_maze(maze_num):
    """
    Run both algorithms on a single random maze.
    Returns results for analysis.
    """
    print(f"\n{'='*50}")
    print(f"MAZE {maze_num}")
    print(f"{'='*50}")

    start, goal, barriers = setup_maze()
    print_maze(start, goal, barriers)

    # Run IDDFS
    visited_iddfs, path_iddfs, time_iddfs = iddfs(start, goal, barriers)

    # Run Best First Search
    visited_bfs, path_bfs, time_bfs = run_best_first_search(start, goal, barriers)

    return {
        "iddfs": {"time": time_iddfs, "path_length": len(path_iddfs)},
        "bfs":   {"time": time_bfs,   "path_length": len(path_bfs)}
    }

# Task 5 - Analyze results across 3 mazes

def analyse_results(results):
    """
    Task 5 - Calculate mean and variance of time and path length
    across 3 mazes for both algorithms.
    """
    print(f"\n{'='*50}")
    print("ANALYSIS - TASK 5")
    print(f"{'='*50}")

    for algo in ["iddfs", "bfs"]:
        times        = [r[algo]["time"]        for r in results]
        path_lengths = [r[algo]["path_length"] for r in results]

        mean_time    = sum(times) / len(times)
        mean_path    = sum(path_lengths) / len(path_lengths)

        var_time = sum((t - mean_time) ** 2 for t in times) / len(times)
        var_path = sum((p - mean_path) ** 2 for p in path_lengths) / len(path_lengths)

        print(f"\n{algo.upper()}:")
        print(f"  Times          : {times}")
        print(f"  Path lengths   : {path_lengths}")
        print(f"  Mean time      : {mean_time:.2f} mins")
        print(f"  Variance time  : {var_time:.2f}")
        print(f"  Mean path len  : {mean_path:.2f}")
        print(f"  Variance path  : {var_path:.2f}")

# Task 6 - Compare 3 different distance measures on 3 mazes


def run_task6():
    """
    Task 6 - Compare 3 different distance measures on 3 mazes
    for both IDDFS and Best First Search.
    Note: IDDFS does not use a heuristic so the distance measure
    only affects edge cost interpretation, not search order.
    Best First Search uses the distance measure as its heuristic.
    """
    heuristics = {
        "Euclidean": euclidean_distance,
        "Manhattan": manhattan_distance,
        "Octile"   : octile_distance
    }

    print(f"\n{'='*50}")
    print("TASK 6 - DISTANCE MEASURE COMPARISON")
    print(f"{'='*50}")

    for h_name, h_func in heuristics.items():
        print(f"\n--- Distance Measure: {h_name} ---")

        iddfs_times = []
        iddfs_paths = []
        bfs_times = []
        bfs_paths = []

        for i in range(1, 4):
            start, goal, barriers = setup_maze()

            # IDDFS - not affected by heuristic but runs on same maze
            _, path_iddfs, time_iddfs = iddfs(start, goal, barriers, verbose=False)
            iddfs_times.append(time_iddfs)
            iddfs_paths.append(len(path_iddfs))

            # BFS - uses distance measure as heuristic
            _, path_bfs, time_bfs = best_first_search(start, goal, barriers, h_func)
            bfs_times.append(time_bfs)
            bfs_paths.append(len(path_bfs))

            print(f"  Maze {i}: IDDFS(time={time_iddfs}, path={len(path_iddfs)}) | BFS(time={time_bfs}, path={len(path_bfs)})")

        # IDDFS stats
        mean_iddfs_time = sum(iddfs_times) / 3
        var_iddfs_time  = sum((t - mean_iddfs_time)**2 for t in iddfs_times) / 3
        mean_iddfs_path = sum(iddfs_paths) / 3
        var_iddfs_path  = sum((p - mean_iddfs_path)**2 for p in iddfs_paths) / 3

        # BFS stats
        mean_bfs_time = sum(bfs_times) / 3
        var_bfs_time  = sum((t - mean_bfs_time)**2 for t in bfs_times) / 3
        mean_bfs_path = sum(bfs_paths) / 3
        var_bfs_path  = sum((p - mean_bfs_path)**2 for p in bfs_paths) / 3

        print(f"\n  IDDFS:")
        print(f"    Mean time     : {mean_iddfs_time:.2f}")
        print(f"    Variance time : {var_iddfs_time:.2f}")
        print(f"    Mean path     : {mean_iddfs_path:.2f}")
        print(f"    Variance path : {var_iddfs_path:.2f}")

        print(f"\n  BFS ({h_name}):")
        print(f"    Mean time     : {mean_bfs_time:.2f}")
        print(f"    Variance time : {var_bfs_time:.2f}")
        print(f"    Mean path     : {mean_bfs_path:.2f}")
        print(f"    Variance path : {var_bfs_path:.2f}")

# ========== Main ========== 

def main():
    results = []
    for i in range(1, 4):
        result = run_single_maze(i)
        results.append(result)

    analyse_results(results)
    run_task6()

if __name__ == "__main__":
    main()