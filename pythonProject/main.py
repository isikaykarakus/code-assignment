import numpy as np
import math
import time
import matplotlib.pyplot as plt
import yaml


# --- Utility Functions  ---
def load_config(config_path):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config
def compute_dual_function_optimized(A_squared_u, Z, u):
    """Purpose: Computes the objective value (dual function) for the optimization problem.
    The dual function is used to measure the quality of the current solution.
    Inputs:
    A_squared_u: The result of the matrix-vector product A^TAu.
    Z: A vector containing the sum of squares of the columns of A.
    u: The current solution vector.
    Output: The value of the dual function, a scalar.
    """
    return 0.5 * u.T @ A_squared_u - Z.T @ u


def compute_gradient_optimized(A_squared_u, Z):
    """Purpose: Computes the gradient of the dual function with respect to the vector u.
    Inputs:
    A_squared_u: The result of the matrix-vector product A^TAu.
    Z: A vector containing the sum of squares of the columns of A.
    Output: The gradient vector."""
    return A_squared_u - Z


def golden_section_search(A_squared, Z, u, d_t, a, b,
                          tol=1e-6, max_iter=1000):
    """Purpose: Performs an exact line search using the golden section
    method to find the optimal step size α.
    Inputs:
    A_squared: A^TA, used to compute the dual function.
    Z: Sum of squares of columns of A.
    u: Current solution vector.
    d_t: Search direction.
    a, b: Interval for the line search.
    tol: Tolerance for stopping the line search.
    max_iter: Maximum number of iterations.
    Output: The step size α that minimizes the dual function along the direction d_t."""

    golden_ratio = (math.sqrt(5) - 1) / 2
    x1 = a + (1 - golden_ratio) * (b - a)
    x2 = a + golden_ratio * (b - a)
    u1 = u + d_t * x1
    u2 = u + d_t * x2
    dual1 = compute_dual_function_optimized(A_squared @ u1, Z, u1)
    dual2 = compute_dual_function_optimized(A_squared @ u2, Z, u2)

    for _ in range(max_iter):
        if abs(b - a) < tol:
            break
        if dual1 < dual2:
            b = x2
            x2 = x1
            dual2 = dual1
            x1 = a + (1 - golden_ratio) * (b - a)
            u1 = u + d_t * x1
            dual1 = compute_dual_function_optimized(A_squared @ u1, Z, u1)
        else:
            a = x1
            x1 = x2
            dual1 = dual2
            x2 = a + golden_ratio * (b - a)
            u2 = u + d_t * x2
            dual2 = compute_dual_function_optimized(A_squared @ u2, Z, u2)

    return (a + b) / 2


def armijo_search(A_squared, Z, u, alpha=1.0, c=0.1, rho=0.5, max_iter=100):

    """Purpose: Performs a backtracking line search using the Armijo condition to find a suitable step size α.
        Inputs:
        A_squared:A^TA
        Z: Sum of squares of columns of A.
        u: Current solution vector.
        alpha, c, rho: Parameters for the line search.
        max_iter: Maximum number of iterations.
        Output: The step size α that satisfies the Armijo condition."""

    grad = compute_gradient_optimized(A_squared @ u, Z)
    gradient_norm = np.linalg.norm(grad)
    f_u = compute_dual_function_optimized(A_squared @ u, Z, u)
    for i in range(max_iter):
        new_u = u - alpha * grad
        f_new_u = compute_dual_function_optimized(A_squared @ new_u, Z, new_u)
        if f_new_u <= f_u - c * alpha * gradient_norm ** 2:
            return alpha
        alpha *= rho
    return alpha


def calculate_step_size(line_search_strategy, iteration, A_squared, Z, u_t, d_t, alpha_max, gradient):
    """Purpose: Determines the step size α_t based on the specified line search strategy.
    Inputs:
    line_search_strategy: Strategy to use for line search (golden_search, armijo_search, or default fixed step size).
    iteration: Current iteration number.
    A_squared, Z, u_t, d_t, alpha_max, gradient: Parameters used in the line search methods.
    Output: The step size α_t."""

    if line_search_strategy == 'golden_search':
        alpha_t = golden_section_search(A_squared, Z, u_t, d_t, a=0, b=alpha_max)
    elif line_search_strategy == 'armijo_search':
        alpha_t = armijo_search(A_squared, Z, u_t, alpha_max)
    else:
        alpha_t = 2 / (iteration + 2)
    return alpha_t


def LMO(grad):
    """Purpose: Implements the Linear Minimization Oracle (LMO) for the Frank-Wolfe algorithm. It returns the index of the minimum element in the gradient vector.
    Inputs:
    grad: Gradient vector.
    Output: The index of the minimum element in grad."""
    return np.argmin(grad)


def compute_vertex_away_or_FW_local(u_t, grad, m, localFW=False):
    """
    Purpose:
    - Compute the away vertex or local Frank-Wolfe vertex depending on the localFW flag.

    Inputs:
    - u_t: Current solution vector.
    - grad: Current gradient vector.
    - m: Dimension of the problem (number of vertices).
    - localFW: If True, compute the local Frank-Wolfe vertex; if False, compute the away vertex.

    Output:
    - v_t: The selected vertex (away or local Frank-Wolfe).
    - v_t_idx: The index of the selected vertex.
    """

    # Identify the active indices, i.e., those indices where u_t > 0
    active_idxs = np.where(u_t > 0)[0]

    if localFW:
        # Local Frank-Wolfe vertex: find the active vertex with the minimum gradient
        min_grad_idx = active_idxs[np.argmin(grad[active_idxs])]
        v_t_idx = min_grad_idx
    else:
        # Away vertex: find the active vertex with the maximum gradient
        max_grad_idx = active_idxs[np.argmax(grad[active_idxs])]
        v_t_idx = max_grad_idx

    # Create the vertex vector
    v_t = np.zeros(m)
    v_t[v_t_idx] = 1.0

    return v_t, v_t_idx


# ---  Frank-Wolfe Algorithm Implementation ---

def frank_wolfe(A, max_iterations, tolerance, line_search_strategy):
    """Purpose: Implements the Frank-Wolfe algorithm for solving the convex optimization problem.
        Steps:
        Initialization: Set up initial variables, including the solution vector u_t and the dual/gradient-related matrices.
        Main Loop:
        Compute the current objective value (dual_t) and gradient (grad).
        Find the direction (d_t) using the LMO.
        Compute the Frank-Wolfe gap and store it.
        Check the convergence condition (gap <= tolerance).
        Update the solution using the computed step size (alpha_t).
        Final Calculation: Calculate the center and radius of the enclosing ball.
        Outputs: Returns the center and radius of the enclosing ball, as well as the lists of objective values and gaps over the iterations."""
    n, m = A.shape

    tolerance = float(tolerance)

    u_t = np.zeros(m)
    u_t[0] = 1.0

    A_sq = 2 * A.T @ A
    Z = np.sum(A ** 2, axis=0)

    dual_list = []
    gap_list = []

    for iteration in range(max_iterations):
        A_sq_u = A_sq @ u_t
        dual_t = compute_dual_function_optimized(A_sq_u, Z, u_t)
        grad = compute_gradient_optimized(A_sq_u, Z)

        s_t_idx = LMO(grad)
        s_t = np.zeros(m)
        s_t[s_t_idx] = 1.0

        d_t = s_t - u_t
        gap = -grad.T @ d_t
        gap_list.append(gap)
        dual_list.append(dual_t)

        if gap <= tolerance:
            break

        alpha_t = calculate_step_size(line_search_strategy, iteration, A_sq, Z, u_t, d_t, 1, grad)

        u_t = (1 - alpha_t) * u_t + alpha_t * s_t

    center = A @ u_t
    radius = np.sqrt(-dual_t)

    return {
        "center": center,
        "radius": radius,
        "dual_list": dual_list,
        "gap_list": gap_list,
        "number_iterations": iteration + 1
    }


# ---  Pairwise Frank-WolfeImplementations ---
def pairwise_frank_wolfe(A, max_iterations, tolerance, line_search_strategy):
    """Purpose: Implements the Pairwise Frank-Wolfe algorithm, which combines the regular Frank-Wolfe direction with an "away" step.
    Steps:
    The main difference from the basic Frank-Wolfe is the inclusion of the "away" step, computed via compute_vertex_away_or_FW_local.
    The direction d_t is calculated as the difference between s_t and v_t (local Frank-Wolfe vertex).
    The rest of the algorithm (convergence check, update step) is similar to the Frank-Wolfe algorithm.
    Outputs: Same as the Frank-Wolfe implementation, but it includes the impact of the "away" steps."""
    n, m = A.shape

    # Initialize
    u_t = np.zeros(m)
    u_t[0] = 1.0  # Initial solution

    A_sq = 2 * A.T @ A
    Z = np.sum(A ** 2, axis=0)

    dual_list = []
    gap_list = []

    for iteration in range(max_iterations):
        # Compute dual and gradient
        A_sq_u = A_sq @ u_t
        dual_t = compute_dual_function_optimized(A_sq_u, Z, u_t)
        grad = compute_gradient_optimized(A_sq_u, Z)

        # Pairwise Frank-Wolfe direction
        s_t_idx = LMO(grad)
        s_t = np.zeros(m)
        s_t[s_t_idx] = 1.0

        v_t, v_t_idx = compute_vertex_away_or_FW_local(u_t, grad, m, localFW=True)
        d_t = s_t - v_t
        gap = -grad.T @ d_t
        gap_list.append(gap)
        dual_list.append(dual_t)

        if gap <= tolerance:
            break

        # Step size using line search
        alpha_t = calculate_step_size(line_search_strategy, iteration, A_sq, Z, u_t, d_t, 1, grad)

        # Update
        u_t = (1 - alpha_t) * u_t + alpha_t * d_t

    center = A @ u_t
    radius = np.sqrt(-dual_t)

    return {
        "center": center,
        "radius": radius,
        "dual_list": dual_list,
        "gap_list": gap_list,
        "number_iterations": iteration + 1
    }

# ---  Projected Gradient Descent Implementation --- implemented for a basic gradient descent with projection.
def projected_gradient_descent(A, max_iterations, tolerance, line_search_strategy):
    """Purpose: Implements the Projected Gradient Descent algorithm, which involves taking a gradient descent step followed by a projection onto the feasible set.
        Steps:
        Compute the gradient.
        Perform a gradient descent update: u_t=_t-grad
        Project the updated solution back onto the feasible set (e.g., the simplex).
        The rest of the algorithm is similar to the Frank-Wolfe algorithm.
        Outputs: Same as the other algorithms."""
    n, m = A.shape

    # Initialize
    u_t = np.ones(m) / m  # Initialize u_t to be a valid point in the simplex

    A_sq = 2 * A.T @ A
    Z = np.sum(A ** 2, axis=0)

    dual_list = []
    gap_list = []

    for iteration in range(max_iterations):
        # Compute dual and gradient
        A_sq_u = A_sq @ u_t
        dual_t = compute_dual_function_optimized(A_sq_u, Z, u_t)
        grad = compute_gradient_optimized(A_sq_u, Z)

        # Gradient descent step with a small learning rate
        learning_rate = 0.01
        u_t = u_t - learning_rate * grad

        # Project u_t back onto the feasible set
        u_t = np.maximum(u_t, 0)  # Example projection onto the non-negative orthant

        # Avoid division by zero and normalize
        sum_u_t = np.sum(u_t)
        if sum_u_t > 0:
            u_t = u_t / sum_u_t  # Normalize to project onto the simplex
        else:
            u_t = np.ones(m) / m  # Reset to the center of the simplex if sum is zero

        gap = np.linalg.norm(grad)
        gap_list.append(gap)
        dual_list.append(dual_t)

        if gap <= tolerance:
            break

    center = A @ u_t
    radius = np.sqrt(-dual_t)

    return {
        "center": center,
        "radius": radius,
        "dual_list": dual_list,
        "gap_list": gap_list,
        "number_iterations": iteration + 1
    }


def main():
    # Load the appropriate configuration file
    config_path = input(
        "Enter the configuration file path (e.g., 'config_frank_wolfe.yaml', 'config_pairwise_frank_wolfe.yaml', or 'config_projected_gradient.yaml'): ")
    config = load_config(config_path)

    A = np.random.rand(2, 100)  # Example data, can be replaced with real data

    # Detect the algorithm type key (it could be 'frank_wolfe', 'pairwise_frank_wolfe', 'projected_gradient_descent', etc.)
    algorithm_key = next(iter(config.keys()))

    algorithm_type = config[algorithm_key]['algorithm']['algorithm_type']
    max_iterations = config[algorithm_key]['algorithm']['max_iterations']
    tolerance = float(config[algorithm_key]['algorithm']['tolerance'])  # Ensure tolerance is a float
    step_size_strategy = config[algorithm_key]['step_size']['strategy']

    # Map the algorithm types to their corresponding functions
    algorithms = {
        'frank_wolfe': frank_wolfe,
        'pairwise_frank_wolfe': pairwise_frank_wolfe,
        'projected_gradient_descent': projected_gradient_descent
    }

    # Get the algorithm function based on the algorithm type
    algorithm_func = algorithms.get(algorithm_type)

    if algorithm_func is None:
        raise ValueError(f"Unknown algorithm type specified: {algorithm_type}")

    # Execute the selected algorithm
    result = algorithm_func(A, max_iterations, tolerance, step_size_strategy)

    # Output results
    print(f"Algorithm: {algorithm_type}")
    print(f"Center: {result['center']}")
    print(f"Radius: {result['radius']}")
    print(f"Number of iterations: {result['number_iterations']}")

    # Plotting the convergence behavior
    plt.plot(result['dual_list'], label="Objective Value")
    plt.xlabel('Iteration')
    plt.ylabel('Objective Value')
    plt.title(f'Convergence of {algorithm_type.replace("_", " ").title()} Algorithm')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()


