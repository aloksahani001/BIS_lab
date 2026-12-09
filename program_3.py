
import numpy as np

# 1. Define Problem - Cities and Coordinates
cities = np.array([
    [0, 0],
    [2, 3],
    [5, 4],
    [6, 1],
    [3, 7]
])

n = len(cities)

# Calculate distance matrix
distance = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        distance[i][j] = np.linalg.norm(
            cities[i] - cities[j]
        )

# Heuristic information
heuristic = 1 / (distance + 1e-10)


# 2. Initialize Parameters
num_ants = 20
iterations = 500

alpha = 1
beta = 2
rho = 0.5
Q = 100

initial_pheromone = 0.1

pheromone = np.ones((n, n)) * initial_pheromone

best_route = None
best_distance = float('inf')


# 3. Construct Solution
def construct_solution():

    start = np.random.randint(n)

    route = [start]
    visited = [start]

    while len(visited) < n:

        current = route[-1]

        # Find unvisited cities
        unvisited = [
            city for city in range(n)
            if city not in visited
        ]

        # Calculate selection probabilities
        probabilities = []

        for city in unvisited:

            value = (
                pheromone[current][city] ** alpha
                * heuristic[current][city] ** beta
            )

            probabilities.append(value)

        probabilities = np.array(probabilities)
        probabilities = probabilities / np.sum(probabilities)

        # Select next city
        next_city = int(np.random.choice(
            unvisited, p=probabilities
        ))

        route.append(next_city)
        visited.append(next_city)

    # Return to starting city
    route.append(start)

    return route


# 4. Calculate Route Distance
def calculate_distance(route):

    total = 0

    for i in range(len(route) - 1):

        total += distance[route[i]][route[i + 1]]

    return total


# 5. Update Pheromones
def update_pheromones(routes, distances):

    global pheromone

    # Evaporation
    pheromone *= (1 - rho)

    # Deposit pheromones
    for route, dist in zip(routes, distances):

        for i in range(len(route) - 1):

            a = route[i]
            b = route[i + 1]

            pheromone[a][b] += Q / dist
            pheromone[b][a] += Q / dist


# 6. Main ACO Algorithm
def ACO():

    global best_route, best_distance

    for iteration in range(iterations):

        routes = []
        distances = []

        # Each ant constructs a route
        for ant in range(num_ants):

            route = construct_solution()
            dist = calculate_distance(route)

            routes.append(route)
            distances.append(dist)

            # Update best solution
            if dist < best_distance:

                best_distance = dist
                best_route = route.copy()

        # Update pheromone trails
        update_pheromones(routes, distances)

    return best_route, best_distance


# 7. Execute and Display
best_route, best_distance = ACO()

print("Best Route:", best_route)
print("Shortest Distance:", round(best_distance, 2))
