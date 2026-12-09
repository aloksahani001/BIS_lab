import math
import numpy as np

# 1. Fitness Function
def fitness(x):
    return -x**2 + 25*x + 100


# 2. Initialize Parameters
num_nests = 25
discovery_probability = 0.25
iterations = 100
step_size = 0.01

bounds = [-10, 30]


# 3. Initialize Population
def initialize_population():

    nests = np.random.uniform(
        bounds[0], bounds[1], num_nests
    )

    return nests


# 4. Generate New Solution using Levy Flight

def levy_flight(x):
    beta = 1.5

    sigma = (
        math.gamma(1 + beta)
        * np.sin(np.pi * beta / 2)
        / (
            math.gamma((1 + beta) / 2)
            * beta
            * 2**((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = np.random.normal(0, sigma)
    v = np.random.normal(0, 1)

    step = u / abs(v)**(1 / beta)

    new_solution = x + step_size * step

    return np.clip(new_solution, bounds[0], bounds[1])


# 5. Main Cuckoo Search Algorithm
def cuckoo_search():

    nests = initialize_population()

    best_nest = nests[np.argmax([
        fitness(x) for x in nests
    ])]

    best_fitness = fitness(best_nest)

    for iteration in range(iterations):

        # Generate new solutions
        for i in range(num_nests):

            new_nest = levy_flight(nests[i])

            j = np.random.randint(num_nests)

            # Replace nest if new solution is better
            if fitness(new_nest) > fitness(nests[j]):
                nests[j] = new_nest

        # Abandon worst nests
        num_abandon = int(
            discovery_probability * num_nests
        )

        fitness_values = np.array([
            fitness(x) for x in nests
        ])

        worst_indices = np.argsort(fitness_values)[:num_abandon]

        for i in worst_indices:

            nests[i] = np.random.uniform(
                bounds[0], bounds[1]
            )

        # Update best nest
        current_best = nests[np.argmax([
            fitness(x) for x in nests
        ])]

        if fitness(current_best) > best_fitness:

            best_nest = current_best
            best_fitness = fitness(best_nest)

    return best_nest, best_fitness


# 6. Execute and Display
best_solution, best_value = cuckoo_search()

print("Best Solution (x):", best_solution)
print("Maximum Fitness:", best_value)
