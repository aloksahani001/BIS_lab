
import numpy as np

# 1. Define Fitness Function
def fitness(position):
    x = position[0]

    return -x**2 + 5*x + 20


# 2. Initialize Parameters
num_particles = 50
dimensions = 1
iterations = 100

w = 0.7
c1 = 1.5
c2 = 1.5

bounds = [-10, 10]


# 3. Initialize Particles
positions = np.random.uniform(
    bounds[0], bounds[1],
    (num_particles, dimensions)
)

velocities = np.random.uniform(
    -1, 1, (num_particles, dimensions)
)

pbest = positions.copy()

pbest_fitness = np.array([
    fitness(p) for p in positions
])

best_index = np.argmax(pbest_fitness)

gbest = pbest[best_index].copy()
gbest_fitness = pbest_fitness[best_index]


# 4. Main PSO Algorithm
for iteration in range(iterations):

    for i in range(num_particles):

        current_fitness = fitness(positions[i])

        # Update Personal Best
        if current_fitness > pbest_fitness[i]:

            pbest[i] = positions[i].copy()
            pbest_fitness[i] = current_fitness

        # Update Global Best
        if current_fitness > gbest_fitness:

            gbest = positions[i].copy()
            gbest_fitness = current_fitness

        # Generate random values
        r1 = np.random.rand(dimensions)
        r2 = np.random.rand(dimensions)

        # Update Velocity
        velocities[i] = (
            w * velocities[i]
            + c1 * r1 * (pbest[i] - positions[i])
            + c2 * r2 * (gbest - positions[i])
        )

        # Update Position
        positions[i] += velocities[i]

        # Keep position within bounds
        positions[i] = np.clip(
            positions[i], bounds[0], bounds[1]
        )


# 5. Display Best Solution
print("Optimal X:", gbest[0])
print("Maximum Fitness:", gbest_fitness)
