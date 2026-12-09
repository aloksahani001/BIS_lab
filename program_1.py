
import numpy as np

# 1. Fitness Function
def fitness(chromosome):
    x = chromosome[0]
    y = chromosome[1]

    return -(x**2 + y**2) + 100


# 2. Initialize Parameters
population_size = 50
genes = 2
generations = 100
mutation_rate = 0.1
crossover_rate = 0.8
bounds = [-10, 10]


# 3. Create Initial Population
def createPopulation(size, bounds):
    return np.random.uniform(
        bounds[0], bounds[1], (size, genes)
    )


# 4. Selection using Tournament Selection
def selection(population, fitness_values):

    indices = np.random.choice(
        len(population), 3, replace=False
    )

    best_index = indices[np.argmax(fitness_values[indices])]

    return population[best_index]


# 5. Arithmetic Crossover
def crossover(parent1, parent2):

    if np.random.rand() < crossover_rate:

        alpha = np.random.rand()

        child1 = alpha * parent1 + (1-alpha) * parent2
        child2 = (1-alpha) * parent1 + alpha * parent2

    else:
        child1 = parent1.copy()
        child2 = parent2.copy()

    return child1, child2


# 6. Gaussian Mutation
def mutation(child, bounds):

    for i in range(genes):

        if np.random.rand() < mutation_rate:

            child[i] += np.random.normal(0, 1)

            child[i] = np.clip(
                child[i], bounds[0], bounds[1]
            )

    return child


# 7. Main Genetic Algorithm
def geneticAlgorithm():

    population = createPopulation(population_size, bounds)

    best_solution = None
    best_fit = float('-inf')
    history = []

    for gen in range(generations):

        # Calculate fitness of every individual
        fitness_values = np.array([
            fitness(ind) for ind in population
        ])

        # Find current best individual
        current_best_index = np.argmax(fitness_values)
        current_best = population[current_best_index]

        if fitness(current_best) > best_fit:

            best_fit = fitness(current_best)
            best_solution = current_best.copy()

        history.append(best_fit)

        # Create next generation
        new_population = []

        while len(new_population) < population_size:

            # Selection
            parent1 = selection(population, fitness_values)
            parent2 = selection(population, fitness_values)

            # Crossover
            child1, child2 = crossover(parent1, parent2)

            # Mutation
            child1 = mutation(child1, bounds)
            child2 = mutation(child2, bounds)

            new_population.append(child1)
            
            if len(new_population) < population_size:
                new_population.append(child2)

        population = np.array(new_population)

    return best_solution, best_fit, history


# 8. Execute and Display
best_solution, best_fit, history = geneticAlgorithm()

print("Optimal Variables (x, y):", best_solution)
print("Maximum Fitness:", best_fit)
