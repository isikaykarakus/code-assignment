"""
Module for deploying optimization algorithms.

This module provides a centralized function to execute different optimization
algorithms based on user configuration. Supported algorithms include:
    1. Frank-Wolfe
    2. Pairwise Frank-Wolfe
    3. Projected Gradient Descent

The module also handles plotting of results and anomaly detection testing.
"""

import logging
import os
import numpy as np
from optimization_algorithms import frank_wolfe, pairwise_frank_wolfe, projected_gradient_descent
from plotting import plot_data_with_meb, plot_metrics

# Retrieve the logger initialized in main.py
logger = logging.getLogger(__name__)

def deploy_algorithm(algorithm, line_search_strategy, config, A, test_data, config_run_path):
    """
    Executes the selected optimization algorithm.

    Args:
        algorithm (str): Name of the algorithm to run ('frank_wolfe', 'pairwise_frank_wolfe', 'projected_gradient_descent').
        line_search_strategy (str): Line search strategy to use (e.g., 'golden', 'armijo').
        config (dict): Configuration parameters for the algorithm and experiment.
        A (numpy.ndarray): Training dataset (features, samples).
        test_data (tuple): Tuple containing test dataset (X_test, y_test).
        config_run_path (str): Path to the folder for saving experiment outputs.

    Returns:
        tuple: 
            - result (dict): Metrics and outputs from the optimization algorithm.
            - test_results (dict or None): Metrics from anomaly detection testing (if test enabled).
    """
    
    # Extract algorithm parameters from configuration
    max_iterations = config['algorithm'].get('max_iterations')
    tolerance = config['algorithm'].get('tolerance')
    alpha_max = config['algorithm'].get('alpha_max')
    test_enabled = config['data'].get('test')
    show_graphs = config['output'].get('show_graphs')
    

    # Map algorithms to their corresponding functions
    algorithms = {
        'frank_wolfe': frank_wolfe,
        'pairwise_frank_wolfe': pairwise_frank_wolfe,
        'projected_gradient_descent': projected_gradient_descent,
    }

    # Validate algorithm selection
    algorithm_func = algorithms.get(algorithm)
    if algorithm_func is None:
        raise ValueError(f"Unknown algorithm specified: {algorithm}")

    # Log experiment details
    logger.info(f"\nStarting algorithm: {algorithm.replace('_', ' ').title()} ({line_search_strategy.replace('_', ' ').title()}.")
    logger.info(f"Max iterations: {max_iterations}, Tolerance: {tolerance}, Line search strategy: {line_search_strategy.replace('_', ' ').title()}")
    
    print(f"\nRunning {algorithm.replace('_', ' ').title()} Algorithm:")
    print(f"Max iterations: {max_iterations} "
          f"\nTolerance: {tolerance} "
          f"\nLine search strategy: {line_search_strategy.replace('_', ' ').title()}")
    
    try:
        # Execute the selected algorithm
        result = algorithm_func(A, max_iterations, tolerance, line_search_strategy, alpha_max)

        # Create a subfolder for this specific algorithm and line search strategy
        algorithm_folder = os.path.join(config_run_path, f"{algorithm}_{line_search_strategy}")
        os.makedirs(algorithm_folder, exist_ok=True)
        
        # Plot metrics and results
        plot_title = f"{algorithm} ({line_search_strategy})".replace('_', ' ').title()
        plot_metrics(result, plot_title, algorithm_folder, show_graphs)
        
        center = result.get("center")
        radius = result.get("radius")
        plot_data_with_meb(A, center, radius, plot_title, algorithm_folder, test_data, show_graphs)
        
        # Perform anomaly detection testing if enabled
        test_results = None
        if test_enabled:
            logging.info(f"\nStarting Anomaly Detection Test for {algorithm.replace('_', ' ').title()} ({line_search_strategy.replace('_', ' ').title()} Algorithm.")
            test_results = test_anomaly_detection(test_data, center, radius)
            
        return (result, test_results)
    
    except Exception as e:
        logger.error(f"Error during algorithm execution: {e}")
        raise


def test_anomaly_detection(test_data, center, radius):
    """
    Performs anomaly detection on the test dataset.

    Args:
        test_data (tuple): Tuple containing test dataset (X_test, y_test).
        center (numpy.ndarray): Center of the Minimum Enclosing Ball (MEB).
        radius (float): Radius of the MEB.

    Returns:
        dict: Metrics from anomaly detection, including precision, recall, F1 score, and confusion matrix values.
    """
    # Confusion matrix components
    TN, TP, FN, FP = 0, 0, 0, 0
    precision, recall, f1 = 0, 0, 0
    
    X_test, y_test = test_data
    num_points = X_test.shape[1] # Number of test samples
    
    for i in range(num_points):
        x_i = X_test[:, i]  # Test sample
        y_i = y_test[i]     # Ground truth label (0: nominal, 1: anomalous)

        
        if y_i not in [0, 1]:
            logging.warning(f"Unexpected value for y_{i}: {y_i}. Expected 0 or 1. Skipping this point.")
            continue  # Skip invalid labels
        
        # Distance from center to test point
        distance = np.linalg.norm(x_i - center)
        
        if y_i == 1:  # Anomalous data point
            if distance > radius:
                TP += 1  # Correctly identified as anomaly
            else:
                FN += 1  # Missed anomaly
        elif y_i == 0:  # Nominal data point
            if distance > radius:
                FP += 1  # Incorrectly identified as anomaly
            else:
                TN += 1  # Correctly identified as nominal
   
    # Compute metrics
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    # Log results
    logger.info(f"Number of test samples: {X_test.shape[1]}")
    logger.info(f"  True Positive: {TP}")
    logger.info(f"  False Negative: {FN}")
    logger.info(f"  False Positive: {FP}")
    logger.info(f"  True Negative: {TN}")
    logger.info(f"  Precision: {round(precision*100, 3)} %")
    logger.info(f"  Recall: {round(recall*100, 3)} %")
    logger.info(f"  F1 Sccore: {round(f1_score*100, 3)} %")
    
    print(f"\nNumber of test samples: {X_test.shape[1]}")
    print(f"  True Positive: {TP}")
    print(f"  False Negative: {FN}")
    print(f"  False Positive: {FP}")
    print(f"  True Negative: {TN}")
    print(f"  Precision: {round(precision*100, 3)}%")
    print(f"  Recall: {round(recall*100, 3)}%")
    print(f"  F1 Sccore: {round(f1_score*100, 3)}%")

    return {
        "Number of test points": X_test.shape[1],
        "Number of Features": X_test.shape[0],
        "Number of Anomalies": int(sum(y_test)),
        "True Positive": TP,
        "True Negative": TN,
        "False Positive": FP,
        "False Negative": FN,
        "Precision": round(precision*100, 3),
        "Recall": round(recall*100, 3),
        "F1 Score": round(f1_score*100, 3)
        }
        
        
        
    
