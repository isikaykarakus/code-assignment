"""
Utility Functions for Optimization Framework

This module provides utility functions for various purposes, including:
    1. Logging: Initialization and configuration of loggers.
    2. Path Management: Incremental folder naming for saving results.
    3. Configuration: Loading YAML configuration files.
    4. Results Management: Saving experiment results in YAML format.
    5. Helper Functions: Formatting and preparing data for saving.

"""

import os
import logging
from datetime import datetime
import yaml

# ---------------------------------------------------------
# 1. Logging: Initialization and configuration of loggers.
# ---------------------------------------------------------
def initialize_logger(experiment_output_path):
    """
    Initializes the logger to save logs to a specified file.

    Args:
        experiment_output_path (str): Path to the output directory for saving logs.

    Returns:
        logging.Logger: Configured logger object.

    This function sets up a file logger to store detailed experiment logs and a console
    logger to display runtime information on the terminal.
    """
    log_filename = f"Experiment_Log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log" 
    log_path = os.path.join(experiment_output_path, log_filename)

    # Set up file-based logging
    logging.basicConfig(
        filename=log_path,
        filemode="a",
        level=logging.INFO,
        format="[ %(asctime)s ] - %(levelname)s - %(lineno)d - %(module)s - %(message)s",
        datefmt="%Y-%m-%d, %H:%M:%S"
    )
    
    # Set up console logging
    logger = logging.getLogger(__name__)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console_handler)

    logger.info("Logger initialized")
    return logger

# ------------------------------------------------------------------
# 2. Path Management: Incremental folder naming for saving results.
# ------------------------------------------------------------------
def experiment_path(base_path, config_name, sep='_'):
    """
    Create a unique folder for each configuration run.

    Args:
        base_path (str): Base directory for experiments.
        config_name (str): Name of the configuration file (e.g., 'config_fw_2d_line_test').
        sep (str): Separator for incremental folder names.

    Returns:
        str: Path to the newly created folder for this configuration run.

    The function ensures that each run creates a new folder with an incremented suffix
    to avoid overwriting previous results.
    """
    head_folder = os.path.join(base_path, config_name)
    os.makedirs(head_folder, exist_ok=True)  # Ensure the top-level folder exists

    # Create an incremental folder for this run
    for n in range(1, 9999):
        run_folder = os.path.join(head_folder, f"{config_name}{sep}{n}")
        if not os.path.exists(run_folder):
            os.makedirs(run_folder)
            return run_folder

    raise RuntimeError(f"Too many folders created for {config_name}")

# ----------------------------------------------------
# 3. Configuration: Loading YAML configuration files.
# ----------------------------------------------------
def load_config(config_name, config_path="configs/"):
    """
    Loads the YAML configuration file.

    Args:
        config_name (str): Name of the YAML configuration file.
        config_path (str): Path to the folder containing the YAML configuration file.

    Returns:
        dict: Configuration parameters as a dictionary.

    This function parses a YAML file and converts it into a Python dictionary for use
    in experiments.
    """
    config_path = config_path.strip()  # Remove leading/trailing whitespace
    with open(os.path.join(config_path, config_name)) as file:
        return yaml.safe_load(file)  # Parse the YAML file into a dictionary

# -----------------------------------------------------------------
# 4. Results Management: Saving experiment results in YAML format.
# -----------------------------------------------------------------
def save_results(output_path, results, config, filename="results.yml"):
    """
    Saves the experiment results and configuration to a YAML file.

    Args:
        output_path (str): Directory where the results file will be saved.
        results (dict): Dictionary containing the results of the experiment.
        config (dict): Configuration settings used for the experiment.
        filename (str): Name of the results file (default: "results.yml").

    Raises:
        ValueError: If results or config are not provided.

    The function formats the results and saves them in YAML format, along with
    the experiment configuration.
    """
    # Validate inputs
    if not results or not isinstance(results, dict):
        raise ValueError("Results must be a valid dictionary.")
    if not config or not isinstance(config, dict):
        raise ValueError("Config must be a valid dictionary.")
    
    train_results = {}
    test_results = {}
    for result_key, output in results.items():
        train_results[result_key] = output[0] 
        test_results[result_key] = output[1]
    
    # Prepare output dictionary
    output = {}
    
    for result_key in results.keys():
        output[result_key.replace('_', ' ').title()] = {
                            "Train Results": train_results_format(train_results[result_key]),
                            "Test Results": test_results[result_key]
                            }
        
    output['Configurations'] = config
    
    # Save to YAML
    result_path = os.path.join(output_path, filename)
    os.makedirs(output_path, exist_ok=True)  # Ensure the directory exists
    with open(result_path, 'w') as file:
        yaml.dump(output, file, sort_keys=False)

    logging.info(f"Results saved as {filename}")

# ---------------------------------------------------------------
# 5. Helper Functions: Formatting and preparing data for saving.
# ---------------------------------------------------------------
def train_results_format(result): 
    """
    Creates a dictionary with results formatted for saving.

    Args:
        result (dict): Dictionary returned by the optimization algorithm.

    Returns:
        dict: Formatted dictionary for saving results.

    This function extracts and formats the key metrics from the results of
    an optimization algorithm for easier interpretation and storage.
    """
    return {
        "Algorithm": result.get("algorithm"),
        "Number of Train Points": result.get("num_points"),
        "Number of Features": result.get("num_features"),
        "MEB Center": result.get("center").tolist(),
        "MEB Radius": float(round(result.get("radius"), 10)),
        "Number of Iterations": result.get("num_iterations"),
        "Dual Function Value": float(round(result.get("dual_functions")[-1], 10)),
        "Dual Gap Value": float(round(result.get("dual_gaps")[-1], 10)),
        "Total CPU Time (ms)": round(result.get("CPU_times")[-1] * 1000, 3),
    }
