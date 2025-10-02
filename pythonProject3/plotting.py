"""
Module for plotting results.

This module provides utilities for visualizing synthetic, real datasets, and optimization results,
including Minimum Enclosing Ball (MEB) visualization and comparisons between algorithms.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
import seaborn as sns
import logging

sns.set_style("darkgrid")

# Use the global logger configuration
logger = logging.getLogger(__name__)


def plot_data_with_meb(A, center, radius, title, path, test_data=None, show=False):
    """
    Plots data points with the Minimum Enclosing Ball (MEB) for 2D, 3D, or high-dimensional data.

    Parameters:
        A (numpy.ndarray): Dataset with shape (features, num_points).
        center (numpy.ndarray): Center of the MEB.
        radius (float): Radius of the MEB.
        title (str): Title for the plot.
        path (str): Directory to save the plot.
        test_data (tuple, optional): Tuple containing test dataset and labels, if available.
        show (bool): Whether to display the plot interactively.

    Raises:
        Exception: If any error occurs during the plotting process.
    """ 
    
    try:
        if A.shape[0] == 2:
            logger.info(f"Processing 2D dataset for visualization.")
            # Plot 2D data with MEB
            x1, x2 = A[0, :], A[1, :]
            fig, ax = plt.subplots()
            ax.scatter(x1, x2, label='Train Points', color='black')  # Train data points
            ax.plot(center[0], center[1], color='blue', marker='o', markersize=7, label='Center')  # MEB center
            
            # Add test data if available
            if test_data and test_data[0] is not None:
                X_test = test_data[0]
                x1_test, x2_test = X_test[0], X_test[1]
                ax.scatter(x1_test, x2_test, color='red', marker='x', label='Test Points', alpha=0.3)

            # Draw the MEB as a circle
            circle = Circle(center, radius, color='green', fill=False, linewidth=2, linestyle='--', label='MEB')
            ax.add_patch(circle)

            ax.set_title(f'2D data with MEB using {title.replace('_', ' ').title()}')
            ax.set_xlabel('X1')
            ax.set_ylabel('X2')
            ax.legend()
            ax.set_aspect('equal', adjustable='datalim')
            
            # Save and display plot            
            plot_path = os.path.join(path, "meb_2d_plot.png")
            os.makedirs(path, exist_ok=True)  # Ensure the directory exists
            plt.savefig(plot_path)
            if show:
                plt.show()
            else:
                plt.close()

        elif A.shape[0] == 3:
            logger.info(f"Processing 3D dataset for visualization.")
            # Plot 3D data with MEB
            x1, x2, x3 = A[0, :], A[1, :], A[2, :]
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(x1, x2, x3, label='Train Points', color='black')  # Train data points
            ax.plot(center[0], center[1], center[2], color='blue', marker='o', markersize=7, label='Center')  # MEB center

            # Add test data if available
            if test_data and test_data[0] is not None:
                X_test = test_data[0]
                x1_test, x2_test, x3_test = X_test[0], X_test[1], X_test[2]
                ax.scatter(x1_test, x2_test, x3_test, color='red', marker='x', label='Test Points', alpha=0.3)

            # Draw the MEB as a wireframe sphere
            u = np.linspace(0, 2 * np.pi, 100)
            v = np.linspace(0, np.pi, 100)
            sphere_x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
            sphere_y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
            sphere_z = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))
            ax.plot_wireframe(sphere_x, sphere_y, sphere_z, color='g', alpha=0.2, label='MEB')

            ax.set_title(f'3D data with MEB using {title.replace('_', ' ').title()}')
            ax.set_xlabel('X1')
            ax.set_ylabel('X2')
            ax.set_zlabel('X3')
            ax.legend()
            
            # Save and display plot
            plot_path = os.path.join(path, "meb_3d_plot.png")
            os.makedirs(path, exist_ok=True)  # Ensure the directory exists
            plt.savefig(plot_path)
            if show:
                plt.show()
            else:
                plt.close()

        else:
            # Handle high-dimensional data using PCA
            logger.info(f"Processing high-dimensional dataset for visualization.")
            # Reduce high-dimensional data to 3D using PCA
            logger.info("Reducing high-dimensional data using PCA for 3D visualization.")
            pca_components = 3
            
            # Apply PCA for dimensionality reduction
            pca = PCA(pca_components)
            reduced_data = pca.fit_transform(A.T).T  # Reduced data shape: (3, num_points)
            reduced_center = pca.transform(center.reshape(1, -1)).flatten()
            # Recalculate the radius in the PCA-projected space
            radius_projected = np.max(np.linalg.norm(reduced_data.T - reduced_center, axis=1))

            if test_data and test_data[0] is not None:
                X_test = test_data[0]
                X_reduced_test = pca.fit_transform(X_test.T).T  
                reduced_test_data = (X_reduced_test, test_data[1])

            # Reuse the 3D plotting logic
            plot_data_with_meb(reduced_data, reduced_center, radius_projected, 
                               f"{title.replace('_', ' ').title()} ({A.shape[0]}D - PCA Reduced)", 
                               path, reduced_test_data, show)

    except Exception as e:
        logger.error(f"Error during plotting: {e}")
        raise


def plot_metrics(result, title, path, show=False):
    """
    Plots various metrics (e.g., dual function values and dual gaps) against iterations and CPU time.

    Parameters:
        result (dict): Dictionary containing the metrics to be plotted, including:
            - "num_iterations" (int): Total number of iterations.
            - "dual_functions" (list): Values of the dual function at each iteration.
            - "dual_gaps" (list): Values of the dual gap at each iteration.
            - "CPU_times" (list): Cumulative CPU times at each iteration.
        title (str): Title prefix for the plots.
        path (str): Directory to save the plots.
        show (bool): Whether to display the plots interactively.

    Raises:
        ValueError: If any required metric is missing in the result dictionary.
    """
    # Extract metrics from the result dictionary
    num_iterations = result.get("num_iterations")
    dual_functions = result.get("dual_functions")
    dual_gaps = result.get("dual_gaps")
    CPU_times = result.get("CPU_times")

    # Validate that all required metrics are present
    if not all([num_iterations, dual_functions, dual_gaps, CPU_times]):
        raise ValueError("One or more required metrics are missing in the result dictionary.")

    # Define the plots to create and their configurations
    plots = [
        {   "x": CPU_times,
            "y": dual_functions,
            "xlabel": "CPU Time",
            "ylabel": "Dual Function Value",
            "filename": "dual_function_vs_cpu_time.png",
            "title": f"{title.replace('_', ' ').title()}: Dual Function vs CPU Time",
        },
        {   "x": range(num_iterations),
            "y": dual_functions,
            "xlabel": "Iterations",
            "ylabel": "Dual Function Value",
            "filename": "dual_function_vs_iterations.png",
            "title": f"{title.replace('_', ' ').title()}: Dual Function vs Iterations",
        },
        {   "x": CPU_times,
            "y": dual_gaps,
            "xlabel": "CPU Time",
            "ylabel": "Dual Gap",
            "filename": "dual_gap_vs_cpu_time.png",
            "title": f"{title.replace('_', ' ').title()}: Dual Gap vs CPU Time",
        },
        {   "x": range(num_iterations),
            "y": dual_gaps,
            "xlabel": "Iterations",
            "ylabel": "Dual Gap",
            "filename": "dual_gap_vs_iterations.png",
            "title": f"{title.replace('_', ' ').title()}: Dual Gap vs Iterations",
        }
    ]

    # Create and save each plot
    for plot in plots:
        plt.figure()
        plt.plot(plot["x"], plot["y"], label=title)  # Plot the metric
        plt.xlabel(plot["xlabel"])  # Set x-axis label
        plt.ylabel(plot["ylabel"])  # Set y-axis label
        plt.title(plot["title"])   # Set plot title
        plt.grid(True)             # Add grid for better readability
        plt.legend()               # Add legend
        
        # Save and display plot
        plot_path = os.path.join(path, plot["filename"])  # Construct file path
        os.makedirs(path, exist_ok=True)  # Ensure the directory exists
        plt.savefig(plot_path)  # Save the plot to file
        if show:
            plt.show() 
        else:
            plt.close() 


def plot_comparisons(results, path, show=False):
    """
    Plots comparisons between different algorithms for metrics such as dual function values and dual gaps.

    Parameters:
        results (dict): Dictionary where keys are algorithm names, and values are dictionaries containing:
            - "num_iterations" (int): Total number of iterations.
            - "dual_functions" (list): Values of the dual function.
            - "dual_gaps" (list): Values of the dual gap.
            - "CPU_times" (list): Cumulative CPU times.
        path (str): Directory to save the comparison plots.
        show (bool): Whether to display the plots interactively.

    Raises:
        KeyError: If any required key is missing in the result dictionary.
    """
    # Extract training results for each algorithm
    train_results = {}
    for result_key, output in results.items():
        train_results[result_key] = output[0]  # Extract the training data (first element of the tuple)

    # Define plots for comparison
    comparisons = [
        {   "x_key": "CPU_times",
            "y_key": "dual_functions",
            "xlabel": "CPU Time",
            "ylabel": "Dual Function Value",
            "filename": "dual_function_vs_cpu_time.png",
            "title": "Comparison: Dual Function vs CPU Time",
        },
        {   "x_key": "num_iterations",
            "y_key": "dual_functions",
            "xlabel": "Iterations",
            "ylabel": "Dual Function Value",
            "filename": "dual_function_vs_iterations.png",
            "title": "Comparison: Dual Function vs Iterations",
        },
        {   "x_key": "CPU_times",
            "y_key": "dual_gaps",
            "xlabel": "CPU Time",
            "ylabel": "Dual Gap",
            "filename": "dual_gap_vs_cpu_time.png",
            "title": "Comparison: Dual Gap vs CPU Time",
        },
        {   "x_key": "num_iterations",
            "y_key": "dual_gaps",
            "xlabel": "Iterations",
            "ylabel": "Dual Gap",
            "filename": "dual_gap_vs_iterations.png",
            "title": "Comparison: Dual Gap vs Iterations",
        }
    ]

    # Generate and save each comparison plot
    for comparison in comparisons:
        plt.figure()
        for algorithm, result in train_results.items():
            x_data = result.get(comparison["x_key"])
            y_data = result.get(comparison["y_key"])
            
            # Handle cases where "num_iterations" is a single integer
            if comparison["x_key"] == "num_iterations" and isinstance(x_data, int):
                x_data = list(range(1, x_data+1))

            # Skip if required data is missing
            if x_data is None or y_data is None:
                logger.warning(f"Missing data for {comparison['x_key']} or {comparison['y_key']} in {algorithm}")
                continue

            # Plot the data for the current algorithm
            plt.plot(x_data, y_data, linewidth=2,  label=algorithm.replace('_', ' ').title(), marker="o", ms=5, markevery=[0, -1])
            plt.xscale('log')

        plt.xlabel(f"{comparison["xlabel"]} (Log Scale)")
        plt.ylabel(f"{comparison["ylabel"]}")
        plt.title(comparison["title"])
        plt.legend()
        plt.grid()
        
        # Save and display plot
        plot_path = os.path.join(path, comparison["filename"])
        os.makedirs(path, exist_ok=True)  # Ensure the directory exists
        plt.savefig(plot_path)
        if show:
            plt.show()
        else:
            plt.close()
        
