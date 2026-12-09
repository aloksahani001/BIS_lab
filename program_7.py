
import random

# 1. Define Fitness Function
def fitness(x, y):
    return x**2 + y**2

# 2. Initialize Parameters
population_size = 50
genes = 32
mutation_rate = 0.02
crossover_rate = 0.8
max_generations = 100

bounds = [-10, 10]

# 3. Generate Random Genetic Sequences
def create_population():
    population = []

    for i in range(population_size):
        chromosome = [
            random.randint(0, 1) for j in range(genes)
        ]

        population.append(chromosome)

    return population

# 4. Gene Expression
def gene_expression(chromosome):

    binary_x = ''.join(map(str, chromosome[:16]))
    binary_y = ''.join(map(str, chromosome[16:]))

    decimal_x = int(binary_x, 2)
    decimal_y = int(binary_y, 2)

    x = bounds[0] + (
        decimal_x / (2**16 - 1)
    ) * (bounds[1] - bounds[0])

    y = bounds[0] + (
        decimal_y / (2**16 - 1)
    ) * (bounds[1] - bounds[0])

    return x, y

# 5. Selection using Tournament Selection
def selection(population, fitness_values):

    selected = random.sample(
        range(population_size), 3
    )

    best = min(
        selected, key=lambda i: fitness_values[i]
    )

    return population[best].copy()

# 6. Crossover
def crossover(parent1, parent2):

    if random.random() < crossover_rate:

        point = random.randint(1, genes - 1)

        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]

    else:

        child1 = parent1.copy()
        child2 = parent2.copy()

    return child1, child2

# 7. Mutation
def mutation(chromosome):

    for i in range(genes):

        if random.random() < mutation_rate:

            chromosome[i] = 1 - chromosome[i]

    return chromosome

# 8. Main Gene Expression Algorithm
def GEA():

    population = create_population()

    best_solution = None
    best_fitness = float('inf')

    for generation in range(max_generations):

        # Gene Expression and Fitness Evaluation
        fitness_values = []

        for chromosome in population:

            x, y = gene_expression(chromosome)

            score = fitness(x, y)

            fitness_values.append(score)

            if score < best_fitness:

                best_fitness = score
                best_solution = chromosome.copy()

        # Create new offspring
        new_population = []

        while len(new_population) < population_size:

            # Selection
            parent1 = selection(population, fitness_values)
            parent2 = selection(population, fitness_values)

            # Crossover
            child1, child2 = crossover(parent1, parent2)

            # Mutation
            child1 = mutation(child1)
            child2 = mutation(child2)

            new_population.append(child1)

            if len(new_population) < population_size:
                new_population.append(child2)

        population = new_population

    return gene_expression(best_solution), best_fitness

# 9. Execute and Display
best_solution, best_value = GEA()

print("Best Solution (x, y):", best_solution)
print("Minimum Fitness:", best_value)
