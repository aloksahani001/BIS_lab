
import numpy as np

# 1. Define Objective Function
def objective_function(position):
    x, y = position
    return x**2 + y**2


# 2. Initialize Parameters
grid_size = 10
N = grid_size * grid_size

MAX = 100
bounds = [-10, 10]

# 3. Initialize Population
cells = np.random.uniform(
    bounds[0], bounds[1], (grid_size, grid_size, 2)
)

# Calculate fitness
fitness = np.zeros((grid_size, grid_size))

for i in range(grid_size):
    for j in range(grid_size):
        fitness[i][j] = objective_function(cells[i][j])


# Find initial best cell
best_index = np.unravel_index(
    np.argmin(fitness), fitness.shape
)

best_solution = cells[best_index].copy()
best_fitness = fitness[best_index]


# 4. Find Neighbours
def find_neighbours(i, j):

    neighbours = []

    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:

            ni = i + di
            nj = j + dj

            if (0 <= ni < grid_size and
                0 <= nj < grid_size and
                (di != 0 or dj != 0)):

                neighbours.append((ni, nj))

    return neighbours


# 5. Update Rule
def update_rule(position, best_neighbour, noise):

    learning_rate = 0.5

    new_position = (
        position
        + learning_rate * (best_neighbour - position)
        + np.random.normal(0, noise, 2)
    )

    return np.clip(
        new_position, bounds[0], bounds[1]
    )


# 6. Main Parallel Cellular Algorithm
iteration = 0

while iteration < MAX:

    new_cells = cells.copy()

    # Update each cell using its neighbours
    for i in range(grid_size):
        for j in range(grid_size):

            neighbours = find_neighbours(i, j)

            # Find best neighbour
            best_neighbour_index = min(
                neighbours,
                key=lambda p: fitness[p]
            )

            best_neighbour = cells[
                best_neighbour_index
            ]

            # Decrease random noise over iterations
            noise = 0.2 * (1 - iteration / MAX) + 0.005

            # Generate new position
            new_cells[i][j] = update_rule(
                cells[i][j],
                best_neighbour,
                noise
            )

    # Evaluate new population
    new_fitness = np.zeros((grid_size, grid_size))

    for i in range(grid_size):
        for j in range(grid_size):

            new_fitness[i][j] = objective_function(
                new_cells[i][j]
            )

    # Replace old population
    cells = new_cells
    fitness = new_fitness

    # Update global best
    current_index = np.unravel_index(
        np.argmin(fitness), fitness.shape
    )

    if fitness[current_index] < best_fitness:

        best_fitness = fitness[current_index]
        best_solution = cells[current_index].copy()

    iteration += 1


# 7. Display Output
print("Best Solution:", best_solution)
print("Best Fitness:", best_fitness)
