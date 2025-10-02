"""
Main script for executing optimization algorithms for the Minimum Enclosing Ball (MEB) problem.

This script serves as the entry point for the project. It performs the following:
1. Parses the command-line arguments to load the configuration file.
2. Sets up logging and experiment directories for saving results.
3. Generates synthetic or real datasets based on the configuration.
4. Executes the selected optimization algorithms (e.g., Frank-Wolfe, Pairwise Frank-Wolfe, Projected Gradient Descent).
5. Visualizes and saves the results, including comparison plots and metrics.

Usage:
    python main2.py --config <path_to_config_file>
"""

import argparse
import os
from utils import initialize_logger, experiment_path, load_config, save_results
from data_generator import generate_dataset
from execution import deploy_algorithm
from plotting import plot_comparisons
import numpy as np

# Parse command-line arguments to obtain the configuration file path
parser = argparse.ArgumentParser(description="Enter the configuration file path (e.g., 'config_frank_wolfe.yaml', 'config_pairwise_frank_wolfe.yaml', or 'config_projected_gradient.yaml'): ")
parser.add_argument('--config', required=True, help="Path to configuration file")
args = parser.parse_args()

if __name__ == "__main__":
    
    # Step 1: Load the configuration file
    config_name = args.config  # Get the file path from the command-line arguments
    config = load_config(config_name, "configs/")  # Load configuration as a dictionary

    # Step 2: Set up the output directory for the experiment
    base_output_path = "experiments"  # Root directory for experiment outputs
    config_folder_name = os.path.splitext(os.path.basename(config_name))[0]  # Folder name derived from config file name
    config_run_path = experiment_path(base_output_path, config_folder_name)  # Unique directory for the current run
    print(f"Experiment outputs will be saved to: {config_run_path}")

    # Step 3: Initialize logging
    logger = initialize_logger(config_run_path)  # Set up the logger to write logs to the output directory

    # Step 4: Generate datasets based on the configuration
    # If test=True in the configuration, the dataset will include test data (nominal + anomalous)
    A, test_data = generate_dataset(config['data'])
    test_enabled = config['data'].get('test')
    if test_enabled:
        logger.info(f"Train dataset shape: {A.shape}")  # Log training dataset shape
        logger.info(f"Test dataset shape: {test_data[0].shape} (Nominal + Anomalous)")  # Log test dataset shape
        logger.info(f"Anomalies in test set: {int(sum(test_data[1]))}/{len(test_data[1])}")  # Log anomaly count
    else:
        logger.info(f"Dataset shape (train only): {A.shape}")  # Log dataset shape if no test data

    logger.info("\nData generation completed. Starting optimization experiments for MEB Problem.")

    # Step 5: Execute the selected optimization algorithm(s)
    algorithm_type = config['algorithm'].get('name')  # List of algorithms to run
    line_search_method = config['algorithm'].get('line_search_strategy')  # Corresponding line search strategies

    results = {}  # Dictionary to store results for all algorithm-line search combinations
    for i in range(len(algorithm_type)):
        algorithm = algorithm_type[i]  # Algorithm name (e.g., 'frank_wolfe')
        line_search = line_search_method[i]  # Line search strategy (e.g., 'armijo')
        result_key = f"{algorithm}_{line_search}"  # Unique key for each combination
        results[result_key] = deploy_algorithm(
            algorithm, line_search, config, A, test_data, config_run_path
        )  # Run the algorithm and store results
        logger.info(f"{algorithm.replace('_', ' ').title()} ({line_search.title()}) deployment completed.")

    # Step 6: Plot and save comparison results
    show_graphs = config['output'].get('show_graphs')  # Boolean flag to display plots
    graph_path = os.path.join(config_run_path)  # Directory for saving plots
    plot_comparisons(results, graph_path, show_graphs)  # Generate comparison plots

    # Step 7: Save the results to a YAML file
    save_results(config_run_path, results, config)  # Save results and configuration
    logger.info("Experiment completed.")