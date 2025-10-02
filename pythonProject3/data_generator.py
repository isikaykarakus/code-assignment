"""
Module for Generating Datasets

This module provides functionalities for generating synthetic datasets (2D, 3D, high-dimensional)
and loading real-world datasets. It supports anomaly detection setups, where:
- The training set contains only nominal data.
- The test set contains both nominal and anomalous data.

The module also preprocesses real datasets by scaling features and splitting them into train-test sets.
"""

import numpy as np
import pandas as pd
import logging
from sklearn.preprocessing import StandardScaler
from scipy.io import arff
from ucimlrepo import fetch_ucirepo 


# Retrieve the logger initialized in main.py
logger = logging.getLogger(__name__)

def generate_dataset(data_config):
    """
    Generates or loads datasets based on the configuration.

    Args:
        data_config (dict): Configuration for data generation or loading, containing:
            - method: Dataset type ('2d', '3d', 'high_dim', or 'real').
            - num_points: Number of points to generate for synthetic data.
            - radius: Radius of the dataset distribution for synthetic data.
            - noise: Noise level added to synthetic datasets.
            - dimensions: Number of dimensions for high-dimensional synthetic data.
            - real_dataset_name: Name of the real dataset to load.
            - test: Whether to split the data into train-test sets.
            - test_split: Proportion of data to allocate to the test set.
            - anomaly_ratio: Ratio of anomalous data to nominal data in the test set.
            - seed: Random seed for reproducibility.

    Returns:
        tuple: X_train, (X_test, y_test)

    This function dynamically generates synthetic datasets or loads real-world datasets
    based on the configuration parameters provided in `data_config`.
    """
    
    # Extract configuration parameters
    method = data_config.get('method')
    num_points = eval(data_config.get('num_points'))
    radius = data_config.get('radius')
    noise = data_config.get('noise')
    dimensions = eval(data_config.get('dimensions'))
    test = data_config.get('test', False)
    test_split = data_config.get('test_split')
    anomaly_ratio = data_config.get('anomaly_ratio')
    seed = data_config.get('seed')
    np.random.seed(seed)  # Set random seed for reproducibility
    
    try:
        # Synthetic Dataset Generation
        if method in ['2d', '3d', 'high_dim']:
            logger.info("Generating synthetic dataset.")
            # Calculate the number of points for training and testing
            num_train_points = int(num_points * (1 - test_split))  # Points in the training set
            num_nominal_test_points = int(num_points * ((1 - anomaly_ratio) * test_split))  # Nominal test points
            num_anomalous_test_points = int(num_points * (anomaly_ratio * test_split))  # Anomalous test points
            X_test = None  # Placeholder for test dataset
            y_test = None  # Placeholder for test labels
            
            if method == '2d':
                if test:
                    # Generate training data
                    X_train = generate_2d_data(num_train_points, radius, noise)  # Shape: (2, num_train_points)
                    # Generate nominal and anomalous test data
                    X_test_nominal = generate_2d_data(num_nominal_test_points, radius, noise)
                    X_test_anomaly = generate_2d_data(num_anomalous_test_points, radius, noise, shift=True)
                    # Combine nominal and anomalous test data
                    X_test = np.hstack((X_test_nominal, X_test_anomaly))  # Shape: (2, num_nominal_test_points + num_anomalous_test_points)
                    # Create labels: 0 for nominal, 1 for anomalous
                    y_test = [0] * num_nominal_test_points + [1] * num_anomalous_test_points  
                else:
                    X_train = generate_2d_data(num_points, radius, noise)  # Shape: (2, num_points)


            elif method == '3d':
                if test:
                    # Generate training data
                    X_train = generate_3d_data(num_train_points, radius, noise)  # Shape: (3, num_train_points)
                    # Generate nominal and anomalous test data
                    X_test_nominal = generate_3d_data(num_nominal_test_points, radius, noise)
                    X_test_anomaly = generate_3d_data(num_anomalous_test_points, radius, noise, shift=True)
                    # Combine nominal and anomalous test data
                    X_test = np.hstack((X_test_nominal, X_test_anomaly))  # Shape: (3, num_nominal_test_points + num_anomalous_test_points)
                    # Create labels: 0 for nominal, 1 for anomalous
                    y_test = [0] * num_nominal_test_points + [1] * num_anomalous_test_points  
                else:
                    X_train = generate_3d_data(num_points, radius, noise)  # Shape: (3, num_points)

            elif method == 'high_dim':
                if test:
                    # Generate training data
                    X_train = generate_high_dim_data(dimensions, num_train_points, radius, noise)  # Shape: (dimensions, num_train_points)
                    # Generate nominal and anomalous test data
                    X_test_nominal = generate_high_dim_data(dimensions, num_nominal_test_points, radius, noise)
                    X_test_anomaly = generate_high_dim_data(dimensions, num_anomalous_test_points, radius*2, noise)
                    # Combine nominal and anomalous test data
                    X_test = np.hstack((X_test_nominal, X_test_anomaly))  # Shape: (dimensions, num_nominal_test_points + num_anomalous_test_points)
                    # Create labels: 0 for nominal, 1 for anomalous
                    y_test = [0] * num_nominal_test_points + [1] * num_anomalous_test_points  
                else:
                    X_train = generate_high_dim_data(dimensions, num_points, radius, noise)  # Shape: (dimensions, num_points)
            
            return X_train, (X_test, y_test)
        
        # Real Dataset Loading    
        elif method == 'real': 
            # Load real datasets
            real_dataset_name = data_config.get('real_dataset_name')

            if not real_dataset_name:
                logger.error("Real dataset name must be specified in the configuration.")
                raise ValueError("Real dataset name is missing in the configuration.")

            if real_dataset_name == "breast_cancer_wisconsin":
                X_train, X_test, y_test = breast_cancer_dataset(real_dataset_name, test_split)
                
            if real_dataset_name == "arrhythmia":
                X_train, X_test, y_test = arrhythmia_dataset(real_dataset_name, test_split)
            
            if real_dataset_name == "hcv":
                X_train, X_test, y_test = hcv_dataset(real_dataset_name, test_split)            
            
            return X_train, (X_test, y_test)

        else:
            logger.error(f"Unknown data generation method: {method}")
            raise ValueError(f"Unknown data generation method: {method}")

    except Exception as e:
        logger.error(f"Error during data generation or loading: {e}")
        raise  

# -----------------------------------------------
# Helper Functions for Synthetic Data Generation
# -----------------------------------------------
    
def generate_2d_data(num_points, radius, noise, shift=False):
    """
    Generates 2D synthetic data with optional shifting for anomaly generation.

    Args:
        num_points (int): Number of points to generate.
        radius (float): Radius of the data distribution.
        noise (float): Noise level added to the data.
        shift (bool): Whether to shift the data for anomaly generation.

    Returns:
        numpy.ndarray: 2D dataset with shape (2, num_points).
    """
    # Generate uniformly spaced angles for circular data generation
    angles = np.linspace(0, 2 * np.pi, num_points)
    # Shift data if generating anomalies, else keep centered
    if shift:
        s1 = np.random.uniform(2 * radius, 3 * radius)
        s2 = np.random.uniform(2 * radius, 3 * radius)
    else:
        s1, s2 = 0, 0
    # Generate x1 and x2 coordinates with added noise
    x1 = s1 + radius * np.cos(angles) + noise * np.random.randn(num_points)
    x2 = s2 + radius * np.sin(angles) + noise * np.random.randn(num_points)
    return np.vstack((x1, x2)) # Shape: (2, num_points)
   
def generate_3d_data(num_points, radius, noise, shift=False):
    """
    Generates 3D synthetic data with optional shifting for anomaly generation.

    Args:
        num_points (int): Number of points to generate.
        radius (float): Radius of the data distribution.
        noise (float): Noise level added to the data.
        shift (bool): Whether to shift the data for anomaly generation.

    Returns:
        numpy.ndarray: 3D dataset with shape (3, num_points).
    """
    # Generate spherical coordinates for uniform distribution
    phi = np.linspace(0, 2 * np.pi, num_points)  # Azimuthal angle
    theta = np.arccos(2 * np.random.rand(num_points) - 1)  # Polar angle
    # Shift data if generating anomalies, else keep centered
    if shift:
        s1 = np.random.uniform(2 * radius, 3 * radius)
        s2 = np.random.uniform(2 * radius, 3 * radius)
        s3 = np.random.uniform(2 * radius, 3 * radius)
    else:
        s1, s2, s3 = 0, 0, 0
    # Generate x1, x2, and x3 coordinates with added noise
    x1 = s1 + radius * np.sin(theta) * np.cos(phi) + noise * np.random.randn(num_points)
    x2 = s2 + radius * np.sin(theta) * np.sin(phi) + noise * np.random.randn(num_points)
    x3 = s3 + radius * np.cos(theta) + noise * np.random.randn(num_points)
    return np.vstack((x1, x2, x3)) # Shape: (3, num_points) 

def generate_high_dim_data(dimensions, num_points, radius, noise):
    """
    Generates high-dimensional synthetic data.

    Args:
        dimensions (int): Number of dimensions for the data.
        num_points (int): Number of points to generate.
        radius (float): Radius of the data distribution.
        noise (float): Noise level added to the data.

    Returns:
        numpy.ndarray: High-dimensional dataset with shape (dimensions, num_points).
    """
    # Generate uniformly distributed data within a hypercube
    high_dim_data = np.random.uniform(-radius, radius, size=(dimensions, num_points))
    # Add Gaussian noise to the data
    high_dim_data += noise * np.random.randn(dimensions, num_points)
    return high_dim_data  # Shape: (dimensions, num_points)

def breast_cancer_dataset(real_dataset_name, test_split):
    """
    Preprocess the Wisconsin Breast Cancer dataset for training and testing.

    Args:
        real_dataset_name (str): Name of the dataset.
        test_split (float): Proportion of the nominal data to use for testing.

    Returns:
        tuple: (X_train, X_test, y_test) - Preprocessed training and testing data.
    """
    # Fetch the dataset from the UCI repository
    # 'name': 'Breast Cancer Wisconsin (Diagnostic)', 
    # 'repository_url': 'https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic', 
    # 'data_url': 'https://archive.ics.uci.edu/static/public/17/data.csv', 
    # 'abstract': 'Diagnostic Wisconsin Breast Cancer Database.'
    breast_cancer_wisconsin_diagnostic = fetch_ucirepo(id=17)
    logger.info(f"Loaded dataset: {real_dataset_name.replace('_', ' ').title()}.")

    # Extract features and target
    X = breast_cancer_wisconsin_diagnostic.data.features  # Features
    y = breast_cancer_wisconsin_diagnostic.data.targets   # Targets

    # Multi-label encode the 'Diagnosis' column
    loc_0 = y.columns.get_loc('Diagnosis')
    y_encoded = y['Diagnosis'].str.get_dummies(sep='B').add_prefix('Diagnosis_')
    y = pd.concat([y.iloc[:, :loc_0], y_encoded, y.iloc[:, loc_0 + 1:]], axis=1)

    X = X.values.T  # Transpose to (features, samples)
    y = y['Diagnosis_M'].to_numpy().ravel()  # Encode 'M' as 1 and 'B' as 0

    # Separate nominal (benign) and anomalous (malignant) data
    nominal_data = X[:, y == 0]
    anomaly_data = X[:, y == 1]

    # Split nominal data into training and testing sets
    num_nominal = nominal_data.shape[1]
    rand_idx = np.arange(num_nominal)
    np.random.shuffle(rand_idx)

    num_train = int(num_nominal * (1 - test_split))
    X_train = nominal_data[:, rand_idx[:num_train]]
    X_test = np.concatenate((nominal_data[:, rand_idx[num_train:]], anomaly_data), axis=1)
    y_test = np.concatenate((np.zeros(X_test.shape[1] - anomaly_data.shape[1]), np.ones(anomaly_data.shape[1])))

    # Scale the data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.T).T
    X_test = scaler.transform(X_test.T).T

    logger.info(f"Data split and scaling completed. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_test

def arrhythmia_dataset(real_dataset_name, test_split):
    """
    Preprocess the Arrhythmia dataset for training and testing.

    Args:
        real_dataset_name (str): Name of the dataset.
        test_split (float): Proportion of the nominal data to be used for testing.

    Returns:
        tuple: (X_train, X_test, y_test) - Preprocessed training and testing data.
    """
    # Load the dataset with predefined column names
    column_names = [f"feature_{i}" for i in range(1, 280)] + ["class"]
    data = pd.read_csv("datasets/arrhythmia/arrhythmia.data", header=None, names=column_names, na_values="?")
    logger.info(f"Loaded dataset: {real_dataset_name.replace('_', ' ').title()}.")

    # Handle missing values by imputing with the column median
    data.fillna(data.median(), inplace=True)

    # Map class labels: 1 -> 0 (nominal), all other classes -> 1 (anomalous)
    data["class"] = data["class"].map(lambda x: 0 if x == 1 else 1)

    # Split features and target variables
    X = data.drop(columns=["class"]).values.T  # Transpose to (features, samples)
    y = data["class"].values  # Extract target labels

    # Separate nominal (class 0) and anomalous (class 1) data
    nominal_data = X[:, y == 0]
    anomaly_data = X[:, y == 1]

    # Shuffle and split nominal data into training and testing sets
    num_nominal = nominal_data.shape[1]
    rand_idx = np.arange(num_nominal)
    np.random.shuffle(rand_idx)

    num_train = int(num_nominal * (1 - test_split))
    X_train = nominal_data[:, rand_idx[:num_train]]  # Training set (nominal data only)
    X_test = np.concatenate((nominal_data[:, rand_idx[num_train:]], anomaly_data), axis=1)  # Test set
    y_test = np.concatenate((np.zeros(X_test.shape[1] - anomaly_data.shape[1]), np.ones(anomaly_data.shape[1])))  # Test labels

    # Scale the data to normalize the feature values
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.T).T  # Scale and transpose back to (features, samples)
    X_test = scaler.transform(X_test.T).T

    # Log dataset processing information
    logger.info(f"Data split and scaling completed. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_test

def hcv_dataset(real_dataset_name, test_split):
    """
    Preprocess the Hepatitis C Virus (HCV) dataset for training and testing.

    Args:
        real_dataset_name (str): Name of the dataset.
        test_split (float): Proportion of the nominal data to be used for testing.

    Returns:
        tuple: (X_train, X_test, y_test) - Preprocessed training and testing data.
    """

    # Fetch the HCV dataset from the UCI repository
    # 'name': 'HCV data', 
    # 'repository_url': 'https://archive.ics.uci.edu/dataset/571/hcv+data', 
    # 'data_url': 'https://archive.ics.uci.edu/static/public/571/data.csv', 
    # 'abstract': 'The data set contains laboratory values of blood donors and Hepatitis C patients and demographic values like age.'
    hcv_data = fetch_ucirepo(id=571)
    logger.info(f"Loaded dataset: {real_dataset_name.replace('_', ' ').title()}.")

    # Extract features and target variables
    X = hcv_data.data.features
    y = hcv_data.data.targets

    # Handle missing values by replacing them with the median of each column
    X = X.fillna({
        'ALB': X['ALB'].median(), 'ALP': X['ALP'].median(), 'AST': X['AST'].median(),
        'BIL': X['BIL'].median(), 'CHE': X['CHE'].median(), 'CHOL': X['CHOL'].median(),
        'CREA': X['CREA'].median(), 'CGT': X['CGT'].median(), 'PROT': X['PROT'].median(),
        'ALT': X['ALT'].median()
    })

    # Multi-label encode the 'Sex' column for binary representation
    loc_0 = X.columns.get_loc('Sex')
    X_encoded = X['Sex'].str.get_dummies(sep='m').add_prefix('sex_')
    X = pd.concat([X.iloc[:, :loc_0], X_encoded, X.iloc[:, loc_0 + 1:]], axis=1)

    # Relabel the target values: 0 for blood donors, 1 for others
    y_new = y.copy()
    y_new.loc[y['Category'] == '0=Blood Donor', 'Category'] = 0
    y_new.loc[y['Category'] != '0=Blood Donor', 'Category'] = 1

    X = X.values.T  # Transpose features to (features, samples)
    y = y_new.to_numpy().ravel()  # Flatten the target array

    # Separate nominal (class 0) and anomalous (class 1) data
    nominal_data = X[:, y == 0]
    anomaly_data = X[:, y == 1]

    # Shuffle and split nominal data into training and testing sets
    num_nominal = nominal_data.shape[1]
    rand_idx = np.arange(num_nominal)
    np.random.shuffle(rand_idx)

    num_train = int(num_nominal * (1 - test_split))
    X_train = nominal_data[:, rand_idx[:num_train]]  # Training set (nominal data only)
    X_test = np.concatenate((nominal_data[:, rand_idx[num_train:]], anomaly_data), axis=1)  # Test set
    y_test = np.concatenate((np.zeros(X_test.shape[1] - anomaly_data.shape[1]), np.ones(anomaly_data.shape[1])))  # Test labels

    # Scale the data to normalize the feature values
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.T).T  # Scale and transpose back to (features, samples)
    X_test = scaler.transform(X_test.T).T

    # Log dataset processing information
    logger.info(f"Data split and scaling completed. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_test


