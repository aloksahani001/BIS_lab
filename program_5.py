
import numpy as np

# 1. Fitness Function
def fitness(x):
    return -x**2 + 25*x + 100


# 2. Initialize Parameters
num_wolves = 30
iterations = 100

bounds = [-10, 30]


# 3. Initialize Population
wolves = np.random.uniform(
    bounds[0], bounds[1], num_wolves
)


# 4. Main Grey Wolf Optimizer
def GWO():

    global wolves

    alpha = 0
    beta = 0
    delta = 0

    alpha_score = float('-inf')
    beta_score = float('-inf')
    delta_score = float('-inf')

    for iteration in range(iterations):

        # Evaluate fitness and identify leaders
        for i in range(num_wolves):

            score = fitness(wolves[i])

            if score > alpha_score:

                delta_score = beta_score
                delta = beta

                beta_score = alpha_score
                beta = alpha

                alpha_score = score
                alpha = wolves[i]

            elif score > beta_score:

                delta_score = beta_score
                delta = beta

                beta_score = score
                beta = wolves[i]

            elif score > delta_score:

                delta_score = score
                delta = wolves[i]

        # Update control parameter
        a = 2 - iteration * (2 / iterations)

        # Update wolf positions
        for i in range(num_wolves):

            r1 = np.random.rand()
            r2 = np.random.rand()

            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            D_alpha = abs(C1 * alpha - wolves[i])
            X1 = alpha - A1 * D_alpha

            r1 = np.random.rand()
            r2 = np.random.rand()

            A2 = 2 * a * r1 - a
            C2 = 2 * r2

            D_beta = abs(C2 * beta - wolves[i])
            X2 = beta - A2 * D_beta

            r1 = np.random.rand()
            r2 = np.random.rand()

            A3 = 2 * a * r1 - a
            C3 = 2 * r2

            D_delta = abs(C3 * delta - wolves[i])
            X3 = delta - A3 * D_delta

            wolves[i] = (X1 + X2 + X3) / 3

            # Keep wolves within bounds
            wolves[i] = np.clip(
                wolves[i], bounds[0], bounds[1]
            )

    return alpha, alpha_score


# 5. Execute and Display
best_solution, best_value = GWO()

print("Best Solution (x):", best_solution)
print("Maximum Fitness:", best_value)
