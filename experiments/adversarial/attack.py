import numpy as np
import bayesflow as bf
from bayesflow.computational_utilities import maximum_mean_discrepancy
import cma


def find_best_perturbation(trainer, x, delta=2):
    posterior_x = trainer.amortizer.sample(
        {"summary_conditions": x.reshape((1, 1, -1))}, 2000
    )

    def objective(epsilon):
        mmds = []
        for i in range(1):
            print(i)
            posterior_perturbed_x = trainer.amortizer.sample(
                {"summary_conditions": (x + epsilon).reshape((1, 1, -1))}, 2000
            )
            mmds.append(
                maximum_mean_discrepancy(posterior_perturbed_x, posterior_x).numpy()
            )

        print(np.mean(mmds))
        return np.mean(mmds)

    epsilon_init = np.zeros_like(x)
    bounds = [(-delta, delta)] * len(x)

    result = minimize(
        lambda eps: -objective(eps), epsilon_init, method="L-BFGS-B", bounds=bounds
    )

    optimal_epsilon = result.x
    perturbed_x = x + optimal_epsilon

    return perturbed_x, optimal_epsilon
