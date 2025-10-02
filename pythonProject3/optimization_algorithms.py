"""
Module implementing optimization algorithms.

This module contains implementations of:
    1. Frank-Wolfe algorithm.
    2. Pairwise Frank-Wolfe algorithm.
    3. Projected Gradient Descent.
    4. Line search strategies.
    5. Other helper functions.

These algorithms are designed for solving convex optimization problems, including
the Minimum Enclosing Ball (MEB) problem.
"""

import numpy as np
import logging
import time
from deprecated import deprecated

# Use the global logger configuration
logger = logging.getLogger(__name__)

#############################
# 1. Frank-Wolfe method. #
#############################


def frank_wolfe(A, max_iterations, tolerance, line_search_strategy, alpha_max):
    """
    Implements the Frank-Wolfe algorithm for solving convex optimization problems.
    Iteratively computes the gradient, selects a search direction using LMO, and updates the solution using the calculated step size.

    Parameters:
        A (numpy.ndarray): Input data matrix (features x samples).
        max_iterations (int): Maximum number of iterations.
        tolerance (float): Convergence tolerance for the dual gap.
        line_search_strategy (str): Step size selection strategy ('golden', 'armijo', etc.).
        alpha_max (float): Maximum allowable step size.

    Returns:
        dict: Results containing the center, radius, dual function values, dual gaps, and CPU times.
    """
    # Problem dimensions and initialization
    _, m = A.shape
    u_t = np.zeros(m) # Initialize the solution vector with a single vertex
    u_t[0] = 1.0  # Start with the first vertex
    
    A_sq = 2 * A.T @ A  # Precompute 2 * A^T A
    Z = np.sum(A**2, axis=0) # Sum of squared norms of columns of A

    # Metrics to track
    dual_functions = []
    dual_gaps = []
    CPU_times = []
    total_time = 0
    
    for iteration in range(max_iterations):
        start_time = time.time()
        
        # Compute the dual objective value and gradient
        A_sq_u = A_sq @ u_t
        dual_func_val = dual_function(A_sq_u, Z, u_t)
        grad = dual_function_gradient(A_sq_u, Z)
        dual_functions.append(dual_func_val)
        
        # Find the search direction using LMO
        s_t_idx = LMO(grad) # Find the index with the smallest gradient
        s_t = np.zeros(m)
        s_t[s_t_idx] = 1.0 # One-hot encode the selected FW vertex

        # Calculate Frank-Wolfe direction and gap
        d_t = s_t - u_t # FW direction
        dual_gap_val = -grad.T @ d_t # Dual gap as the dot product of gradient and direction
        dual_gaps.append(dual_gap_val)
        
        # Log outputs every 5 iterations
        if (iteration) % 5 == 0:
            logger.info(f"\n       ITERATION # {iteration}")
            logger.info(f"Dual function value: {dual_func_val}")
            logger.info(f"Dual gap value: {dual_gap_val}")
        
        # Check convergence: Stop if the dual gap is within tolerance
        if dual_gap_val <= float(tolerance):
            logger.info(f"Convergence achieved at iteration {iteration}.")
            # Track CPU time
            iteration_time = time.time() - start_time
            total_time += iteration_time
            CPU_times.append(total_time)            
            break

        # Compute the step size using the specified line search strategy
        alpha_t = calculate_step_size(line_search_strategy, iteration, A_sq, Z, u_t, d_t, alpha_max)       
        alpha_t = max(0.0, alpha_t) 
        # Log outputs every 5 iterations
        if (iteration) % 5 == 0:
            logger.info(f"Step size: {alpha_t}")
        
        # Update the solution vector
        u_t = (1 - alpha_t) * u_t + alpha_t * s_t # Update the solution
        u_t = np.maximum(u_t, 0)  # Ensure non-negativity
        
        # Track CPU time
        iteration_time = time.time() - start_time
        total_time += iteration_time
        CPU_times.append(total_time)

    # Compute the final center and radius of the enclosing ball
    center = A @ u_t # Center as the weighted sum of points
    radius = np.sqrt(-dual_func_val) # Radius from the dual objective value
    
    logger.info("\nFrank-Wolfe algorithm completed:")
    logger.info(f"  Center: {center}")
    logger.info(f"  Radius: {radius}")
    logger.info(f"  Final dual function value: {dual_func_val}")
    logger.info(f"  Final FW dual gap value: {dual_gap_val}")
    logger.info(f"  Total CPU time: {total_time}")
    logger.info(f"  Number of iterations: {iteration + 1}")
    
    print("\nFrank-Wolfe algorithm completed:")
    print(f"    Center (first 3 dimensions): {center[:3]}")
    print(f"    Radius: {radius}")
    print(f"    Final dual function value: {dual_func_val}")
    print(f"    Final FW dual gap value: {dual_gap_val}")
    print(f"    Total CPU time: {total_time}")
    print(f"    Number of iterations: {iteration + 1}")

    return {
        "algorithm": "frank_wolfe",
        "num_points": A.shape[1],
        "num_features": A.shape[0],
        "center": center, 
        "radius": radius, 
        "dual_functions": dual_functions, 
        "dual_gaps": dual_gaps, 
        "line_search_strategy": line_search_strategy,
        "num_iterations": iteration + 1,
        "CPU_times": CPU_times
        }

def LMO(grad): # Linear Minimization Oracle (LMO) function
    """
    Linear Minimization Oracle (LMO).
    Finds the index of the vertex minimizing the linearized objective (linear approximation) in the Frank-Wolfe step.
    The Frank-Wolfe algorithm uses the LMO to determine the direction to move in the feasible domain.

    Args:
        grad (numpy.ndarray): Gradient vector of the objective function.

    Returns:
        int: Index of the vertex minimizing the linearized objective.
    """
    # Return the index of the smallest gradient value
    return np.argmin(grad)


######################################
# 2. Pairwise Frank-Wolfe method. #
######################################

def pairwise_frank_wolfe(A, max_iterations, tolerance, line_search_strategy, alpha_max):
    """
    Implements the Pairwise Frank-Wolfe algorithm for solving convex optimization problems.
    The method combines the Frank-Wolfe direction with an "away" step to reduce zig-zagging and improve convergence.

    Parameters:
        A (numpy.ndarray): Input data matrix (features x samples).
        max_iterations (int): Maximum number of iterations.
        tolerance (float): Convergence tolerance for the dual gap.
        line_search_strategy (str): Step size selection strategy ('golden', 'armijo', etc.).
        alpha_max (float): Maximum allowable step size.

    Returns:
        dict: Results containing the center, radius, dual function values, dual gaps, and CPU times.
    """
    # Initialize variables
    _, m = A.shape
    u_t = np.zeros(m)  # Start with a single vertex
    u_t[0] = 1.0  # Initialize with the first vertex
    
    # Precompute matrices for dual function
    A_sq = 2 * A.T @ A  # Computes 2 * A^T A for the objective
    Z = np.sum(A**2, axis=0)  # Row-wise squared norms of A
    
    # Metrics to track progress
    dual_functions = []
    dual_gaps = []
    CPU_times = []
    total_time = 0
    
    for iteration in range(max_iterations):
        start_time = time.time()

        # Compute the dual objective value and gradient
        A_sq_u = A_sq @ u_t
        dual_func_val = dual_function(A_sq_u, Z, u_t)
        grad = dual_function_gradient(A_sq_u, Z)
        dual_functions.append(dual_func_val)

        # Compute the Frank-Wolfe and away steps
        s_t_idx = LMO(grad) # Find the FW vertex
        s_t = np.zeros(m)
        s_t[s_t_idx] = 1.0 # One-hot encode the selected FW vertex

        v_t, v_t_idx = vertex_away(u_t, grad)  # Away vertex


        # Combine directions for Pairwise Frank-Wolfe
        d_FW = s_t - u_t  # Frank-Wolfe direction
        d_AS = u_t - v_t  # Away-step direction
        d_PFW = d_FW + d_AS  # Combined Pairwise Frank-Wolfe direction
        
        # Compute the FW gap and away gap, pick a "pairwise gap" as max
        gap_FW = -grad.dot(s_t - u_t)  # Frank-Wolfe gap
        gap_A = -grad.dot(u_t - v_t)  # Away-step gap
        dual_gap_val = max(gap_FW, gap_A)
        dual_gaps.append(dual_gap_val)
        
        # Log outputs every 5 iterations
        if (iteration) % 5 == 0:
            logger.info(f"\n       ITERATION # {iteration}")
            logger.info(f"Dual function value: {dual_func_val}")
            logger.info(f"Dual gap value: {dual_gap_val}")
        
        # Check convergence: Stop if the dual gap is within tolerance
        if dual_gap_val <= float(tolerance):
            logger.info(f"Convergence achieved at iteration {iteration}.")
            # Track CPU time
            iteration_time = time.time() - start_time
            total_time += iteration_time
            CPU_times.append(total_time)            
            break

        # Compute the step size using the specified line search strategy
        gamma_max = u_t[v_t_idx]  # Maximum feasible step for away direction
        alpha_t = calculate_step_size(line_search_strategy, iteration, A_sq, Z, u_t, d_PFW, alpha_max= gamma_max)
        alpha_t = max(0.0, min(alpha_t, gamma_max)) # Ensure step size is valid
        
        # Log outputs every 5 iterations
        if (iteration) % 5 == 0:
            logger.info(f"Step size: {alpha_t}")
        
        # Update the solution vector
        u_t = u_t + alpha_t * d_PFW
        u_t = np.maximum(u_t, 0)  # Ensure non-negativity
               
        # Track CPU time
        iteration_time = time.time() - start_time
        total_time += iteration_time
        CPU_times.append(total_time)

    # Final results: center and radius
    center = A @ u_t # Center as the weighted sum of points
    radius = np.sqrt(-dual_func_val) # Radius from the dual objective value

    logger.info("\nPairwise Frank-Wolfe algorithm completed:")
    logger.info(f"  Center: {center}")
    logger.info(f"  Radius: {radius}")
    logger.info(f"  Final dual function value: {dual_func_val}")
    logger.info(f"  Final FW dual gap value: {dual_gap_val}")
    logger.info(f"  Total CPU time: {total_time}")
    logger.info(f"  Number of iterations: {iteration + 1}")
    
    print("\nPairwise Frank-Wolfe algorithm completed:")
    print(f"    Center (first 3 dimensions): {center[:3]}")
    print(f"    Radius: {radius}")
    print(f"    Final dual function value: {dual_func_val}")
    print(f"    Final FW dual gap value: {dual_gap_val}")
    print(f"    Total CPU time: {total_time:.3e}")
    print(f"    Number of iterations: {iteration + 1}")

    return {
        "algorithm": "pairwise_frank_wolfe",
        "num_points": A.shape[1],
        "num_features": A.shape[0],
        "center": center, 
        "radius": radius, 
        "dual_functions": dual_functions, 
        "dual_gaps": dual_gaps, 
        "line_search_strategy": line_search_strategy,
        "num_iterations": iteration + 1,
        "CPU_times": CPU_times
        }


def vertex_away(u_t, grad):
    """
    Finds the vertex with the maximum gradient value in the active set for the away step.

    Parameters:
        u_t (numpy.ndarray): Current solution vector (weights of the vertices).
        grad (numpy.ndarray): Gradient vector of the objective function.

    Returns:
        tuple: One-hot encoded away vertex and its index.
    """
    
    # Active set contains vertices with non-zero weights
    active_idxs = np.where(u_t > 1e-15)[0]
    
    # Handle edge case: No active vertices
    if len(active_idxs) == 0:
    # if active set is empty, fallback to the largest weight
        active_idxs = [np.argmax(u_t)]
    
    # Select the vertex with the maximum gradient value
    max_grad_idx = active_idxs[np.argmax(grad[active_idxs])]
    v_t = np.zeros_like(u_t)
    v_t[max_grad_idx] = 1.0 # One-hot encode the away vertex
    
    # Return the away vertex and its index.
    return v_t, max_grad_idx

@deprecated(reason="This method is deprecated. Use vertex_away() instead.")
def vertex_away_or_localFW(u_t, grad, m, localFW=False):
    """
    Computes either the away vertex (for Pairwise Frank-Wolfe) or the local Frank-Wolfe vertex based on the localFW flag.
    Selects a vertex based on the gradient and active indices of the current solution.
    Pairwise Frank-Wolfe requires "away" steps to refine convergence.

    Args:
        u_t (numpy.ndarray): Current solution vector.
        grad (numpy.ndarray): Current gradient vector.
        m (int): Dimension of the problem (number of vertices).
        localFW (bool): If True, computes the local Frank-Wolfe vertex; otherwise, computes the away vertex.

    Returns:
        tuple: A tuple containing the selected vertex (numpy.ndarray) and its index (int).
    """
    # Step 1: Identify active indices in the current solution.
    # These indices correspond to the vertices currently contributing to the solution.
    active_idxs = np.where(u_t > 0)[0]

    # Step 2: Handle the edge case where there are no active indices.
    if len(active_idxs) == 0:
        raise ValueError("No active indices found. Solution vector u_t may be invalid.")

    # Step 3: Choose the vertex based on the localFW flag.
    if localFW: # Local Frank-Wolfe vertex: 
        # Among the active vertices, find the one with the minimum gradient value.
        # The gradient is evaluated only for active indices.
        min_grad_idx = active_idxs[np.argmin(grad[active_idxs])] # Index of the minimum gradient in active set
        v_t_idx = min_grad_idx # Assign the selected vertex index
    
    else: # Away vertex: 
        # Among the active vertices, find the one with the maximum gradient value.
        # The gradient is evaluated only for active indices.
        max_grad_idx = active_idxs[np.argmax(grad[active_idxs])]  # Index of the maximum gradient in active set
        v_t_idx = max_grad_idx # Assign the selected vertex index
        
    # Step 4: Create the selected vertex as a one-hot encoded vector.
    v_t = np.zeros(m)  # Initialize a zero vector of size m (number of vertices)
    v_t[v_t_idx] = 1.0  # Set the selected vertex index to 1 (one-hot representation)

    # Step 5: Return the selected vertex and its index.
    return v_t, v_t_idx

#########################################
# 3. Projected Gradient Descent method. #
#########################################

def projected_gradient_descent_v2(A, max_iterations, tolerance, line_search_strategy, alpha_max):
    """
    HOCANIN MATLAB CODE UYARLAMASI
    
    TODO: update docstring and inline comments after the completion of the function 
    """

    # Initialize variables
    n = A.shape[1]  # Number of points
    x = np.ones(n) / n  # Start with a uniform distribution on the simplex
    gamma = 1e-4  # Armijo line search parameter
    proj_simplex = lambda y: np.maximum(y - np.max((np.cumsum(np.sort(y)[::-1]) - 1) / np.arange(1, len(y) + 1)), 0)

    # Metrics to track
    dual_functions = []
    dual_gaps = []
    CPU_times = []
    total_time = 0

    t_start = time.time()
    fx = None  # Initialize the objective value
    for iteration in range(max_iterations):
        iteration_start = time.time()

        # Compute the gradient and objective value
        Qx = A.T @ (A @ x)  # Equivalent to Qx in the MATLAB code
        fx = 0.5 * x @ Qx - np.sum(x)  # Objective value
        gradient = Qx - 1  # Gradient of the objective function

        # Store the dual function value
        dual_functions.append(fx)

        # Compute the projected direction
        x_new = proj_simplex(x - gradient)  # Projected gradient step
        direction = x_new - x  # Update direction

        # Compute the Frank-Wolfe dual gap (for monitoring)
        gap = -gradient @ direction
        dual_gaps.append(gap)

        # Stopping criteria
        if gap <= float(tolerance):
            # Update CPU time
            iteration_time = time.time() - iteration_start
            total_time += iteration_time
            CPU_times.append(total_time)
            break

        # Armijo line search for step size
        alpha = 1.0
        dQd = direction @ (A.T @ (A @ direction))  # d'Qd term
        while True:
            fx_trial = fx + alpha * (gap + 0.5 * alpha * dQd)  # Trial objective value
            if fx_trial <= fx + gamma * alpha * gap:
                x += alpha * direction  # Update the solution
                break
            alpha *= 0.5  # Reduce step size
            if alpha <= 1e-20:
                break

        # Update CPU time
        iteration_time = time.time() - iteration_start
        total_time += iteration_time
        CPU_times.append(total_time)

    # Compute the final center and radius of the MEB
    center = A @ x  # Weighted center
    radius = np.sqrt(fx + np.sum(x))  # Radius

    #import pdb
    #pdb.set_trace()
    
    return {
        "algorithm": "projected_gradient_descent",
        "num_points": A.shape[1],
        "num_features": A.shape[0],
        "center": center,
        "radius": radius,
        "dual_functions": dual_functions,
        "dual_gaps": dual_gaps,
        "line_search_strategy": "armijo",
        "num_iterations": iteration + 1,
        "CPU_times": CPU_times
    }


def projected_gradient_descent(A, max_iterations, tolerance, line_search_strategy, alpha_max):
    """
    Implements the Projected Gradient Descent algorithm.

    TODO: update docstring and inline comments after the completion of the function 
    """
    _, m = A.shape
    u_t = np.ones(m) / m  # Uniform initialization on the simplex
    prev_u_t = u_t.copy()
    A_sq = 2 * A.T @ A
    Z = np.sum(A**2, axis=0)

    dual_list = []
    gap_list = []
    CPU_times = []
    total_time = 0

    for iteration in range(max_iterations):
        start_time = time.time()
        
        # Log outputs every 5 iterations
        if (iteration) % 5 == 0:
            logger.info(f"\n       ITERATION # {iteration}")
            
        # Compute dual and gradient
        A_sq_u = A_sq @ u_t
        dual_t = dual_function(A_sq_u, Z, u_t)
        grad = dual_function_gradient(A_sq_u, Z)
        dual_list.append(dual_t)
        
        # Compute step size
        d_t = -grad  # Default search direction
        alpha_t = calculate_step_size(line_search_strategy, iteration, A_sq, Z, u_t, d_t, alpha_max)
        alpha_t = min(alpha_t, 0.5)  # Cap step size for stability
        if (iteration) % 5 == 0:
            logger.info(f"Step size: {alpha_t}")

        # Update the solution with step size
        u_t -= alpha_t * grad

        #TODO: project to simplexe bak
        # Project onto the simplex
        u_t = project_to_simplex(u_t)

        # Compute gap and log
        gap = np.linalg.norm(grad)
        gap_list.append(gap)

        #import pdb
        #pdb.set_trace()
        # Stopping criteria: Check for convergence
        # or np.linalg.norm(prev_u_t - u_t) <= float(tolerance)
        if np.linalg.norm(prev_u_t - u_t) <= float(tolerance):
            logger.info(f"Convergence achieved at iteration {iteration}.")
            # Track CPU time
            iteration_time = time.time() - start_time
            total_time += iteration_time
            CPU_times.append(total_time)            
            break
        
        prev_u_t = u_t.copy()
        # Track CPU time
        iteration_time = time.time() - start_time
        total_time += iteration_time
        CPU_times.append(total_time)

    center = A @ u_t
    radius = np.sqrt(-dual_t)

    logger.info("\nProjected Gradient Descent algorithm completed:")
    logger.info(f"Center: {center}")
    logger.info(f"Radius: {radius}")
    logger.info(f"Final dual function value: {dual_t}")
    logger.info(f"Final dual gap value: {gap}")
    logger.info(f"Total CPU time: {total_time}")
    logger.info(f"Number of iterations: {iteration + 1}")
    
    print("\nProjected Gradient Descent algorithm completed:")
    print(f"Center (first 3 dimensions): {center[:3]}")
    print(f"Radius: {radius}")
    print(f"Final dual function value: {dual_t}")
    print(f"Final dual gap value: {gap}")
    print(f"Total CPU time: {total_time}")
    print(f"Number of iterations: {iteration + 1}")

    return {
        "algorithm": "projected_gradient_descent",
        "num_points": A.shape[1],
        "num_features": A.shape[0],
        "center": center, 
        "radius": radius, 
        "dual_functions": dual_list, 
        "dual_gaps": gap_list,
        "line_search_strategy": line_search_strategy,
        "num_iterations": iteration + 1,
        "CPU_times": CPU_times
        }


#"Fast Projection onto the Simplex and the l_1-ball" - Laurent Condat algorithm for
#Efficiency: Condat's method has a linear time complexity O(nlogn), where n is the dimension of the vector.
#Simplicity: It is easy to implement and avoids iterative methods like gradient descent.
#Accuracy: Ensures an exact projection onto the simplex, unlike ad-hoc fixes like np.maximum followed by normalization.
def project_to_simplex(y):
    """
    TODO: update docstring and inline comments after the completion of the function 
    
    Projects a vector onto the simplex {x | x >= 0, sum(x) = 1}.
    
    How It Works:
        Sort the components of y in descending order.
        Compute a threshold t such that the components satisfy the simplex constraint.
        Subtract the threshold and clip negative values to 0.

    Args:
        y (numpy.ndarray): Input vector.

    Returns:
        numpy.ndarray: Projected vector.
    """
    n = len(y)
    sorted_y = np.sort(y)[::-1]  # Sort in descending order
    cumulative_sum = np.cumsum(sorted_y)
    t = (cumulative_sum - 1) / np.arange(1, n + 1)
    rho = np.where(sorted_y > t)[0][-1] # Find the largest rho
    theta = t[rho]
    return np.maximum(y - theta, 0) # Projected vector


##############################
# 4. Line search strategies. #
##############################

def golden_section_search(A_squared, Z, u_t, d_t, a, b, tol=1e-6, max_iter=1000):
    """
    Performs a line search using the golden section method to optimize the step size.

    Parameters:
        A_squared (numpy.ndarray): Precomputed matrix (A^T A).
        Z (numpy.ndarray): Sum of squared column norms of matrix A.
        u_t (numpy.ndarray): Current solution vector.
        d_t (numpy.ndarray): Search direction vector.
        a (float): Start of the search interval.
        b (float): End of the search interval.
        tol (float): Convergence tolerance for the line search.
        max_iter (int): Maximum number of iterations for the line search.

    Returns:
        float: Optimal step size.
    """
    golden_ratio = (np.sqrt(5) - 1) / 2  # Golden ratio constant
    x1 = a + (1 - golden_ratio) * (b - a)
    x2 = a + golden_ratio * (b - a)

    for _ in range(max_iter):
        if abs(b - a) < tol:
            break
        # Evaluate the dual objective at new points along the direction
        u1 = u_t + d_t * x1
        u2 = u_t + d_t * x2
        f1 = 0.5 * u1.T @ (A_squared @ u1) - Z.T @ u1
        f2 = 0.5 * u2.T @ (A_squared @ u2) - Z.T @ u2

        # Update search interval
        if f1 < f2:
            b = x2
            x2 = x1
            x1 = a + (1 - golden_ratio) * (b - a)
        else:
            a = x1
            x1 = x2
            x2 = a + golden_ratio * (b - a)
            
    # Return the midpoint of the final interval
    return (a + b) / 2

def armijo_search(A_squared, Z, u_t, d_t, alpha_max: float, delta, gamma, max_iter=100) -> float:
    """
    Performs Armijo line search to find a step size satisfying the Armijo condition.

    Parameters:
        A_squared (numpy.ndarray): Precomputed matrix (A^T A).
        Z (numpy.ndarray): Sum of squared column norms of matrix A.
        u_t (numpy.ndarray): Current solution vector.
        d_t (numpy.ndarray): Search direction vector.
        alpha_max (float): Maximum allowable step size.
        delta (float): Reduction factor for step size.
        gamma (float): Armijo condition scaling parameter.
        max_iter (int): Maximum number of iterations for the line search.

    Returns:
        float: Step size satisfying the Armijo condition.

    Raises:
        ValueError: If a suitable step size is not found within the maximum iterations.
    """
        
    A_sq_u = A_squared @ u_t
    grad = dual_function_gradient(A_sq_u, Z) # Gradient of the dual function
    current_dual = dual_function(A_sq_u, Z, u_t) # Current dual function value
                
    m = 0  
    alpha = alpha_max  # Start with the maximum allowable step size
    
    while m < max_iter:
        new_u = u_t + alpha * d_t 
        new_dual = dual_function(A_squared @ new_u, Z, new_u)
        
        # Check the Armijo condition
        if new_dual <= current_dual + gamma * alpha * (grad.T @ d_t):
            return alpha # Return the determined learning rate

        alpha = delta * alpha # Reduce the step size and repeat the check
        m += 1
    
    raise ValueError(f"Armijo rule failed to converge to a suitable step size within {max_iter} iterations.")

##############################
# 5. Other helper functions. #
##############################

def dual_function(A_squared_u, Z, u):
    """
    Computes the dual function value for the optimization problem.
    The dual function helps evaluate how close the current solution is to optimality.

    Parameters:
        A_squared_u (numpy.ndarray): Precomputed matrix-vector product A^T A u.
        Z (numpy.ndarray): Sum of squared column norms of matrix A.
        u (numpy.ndarray): Current solution vector.

    Returns:
        float: Value of the dual function.
    """
    # Dual function formulation 
    return 0.5 * u.T @ A_squared_u - Z.T @ u

def dual_function_gradient(A_squared_u, Z):
    """
    Computes the gradient of the dual function.

    Parameters:
        A_squared_u (numpy.ndarray): Precomputed matrix-vector product A^T A u.
        Z (numpy.ndarray): Sum of squared column norms of matrix A.

    Returns:
        numpy.ndarray: Gradient vector of the dual function.
    """
    # Gradient is the derivative of the dual function w.r.t. u
    return A_squared_u - Z

def calculate_step_size(line_search_strategy, iteration, A_squared=None, 
                        Z=None, u_t=None, d_t=None, alpha_max=None):
    """
    Determines the step size using the specified line search strategy.

    Parameters:
        line_search_strategy (str): Strategy for line search ('golden', 'armijo', or 'diminishing').
        iteration (int): Current iteration number.
        A_squared (numpy.ndarray, optional): Precomputed matrix (A^T A) for gradient calculations.
        Z (numpy.ndarray, optional): Sum of squared column norms of matrix A.
        u_t (numpy.ndarray, optional): Current solution vector.
        d_t (numpy.ndarray, optional): Search direction vector.
        alpha_max (float, optional): Maximum allowable step size.

    Returns:
        float: Calculated step size.
    """
    alpha_max = min(alpha_max, 1)  # Ensure step size does not exceed 1  

    if line_search_strategy == 'golden':
        # Golden section search for step size optimization
        if (iteration) % 5 == 0:
            logger.info("Using Golden Section Search line search strategy.")
        return golden_section_search(A_squared, Z, u_t, d_t, a=0, b=1)
    
    elif line_search_strategy == 'armijo':
        # Armijo line search for step size selection
        delta=0.70 # Reduction factor for step size
        gamma=0.10 # Armijo condition scaling parameter
        if (iteration) % 5 == 0:
            logger.info("Using Armijo line search strategy.")
            logger.info(f"Armijo parameters: delta={delta}, gamma={gamma}") 
        return armijo_search(A_squared, Z, u_t, d_t, alpha_max, delta, gamma)
    else:
        # Default diminishing step size rule
        if (iteration) % 5 == 0:
            logger.info("Using diminishing step size strategy.")
        return 2 / (iteration + 2)  # Common diminishing rule
