"""
Data loading utilities for Iris Classification project
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import LabelEncoder
import os


def load_iris_data():
    """
    Load Iris dataset from sklearn
    
    Returns:
        tuple: (X, y, feature_names, target_names)
    """
    iris = load_iris()
    X = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target_names[iris.target], name='species')
    
    return X, y, iris.feature_names, iris.target_names


def load_processed_data(data_type='original'):
    """
    Load processed data from feature engineering step
    
    Args:
        data_type (str): Type of processed data ('original', 'standard', 'minmax', 'enhanced')
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    data_path = '../data/processed/'
    
    # Load features
    X_train = pd.read_csv(f'{data_path}X_train_{data_type}.csv')
    X_test = pd.read_csv(f'{data_path}X_test_{data_type}.csv')
    
    # Load targets
    y_train = pd.read_csv(f'{data_path}y_train_{data_type}.csv').squeeze()
    y_test = pd.read_csv(f'{data_path}y_test_{data_type}.csv').squeeze()
    
    return X_train, X_test, y_train, y_test


def encode_target(y_train, y_test):
    """
    Encode target variables for sklearn models
    
    Args:
        y_train: Training target variable
        y_test: Test target variable
    
    Returns:
        tuple: (y_train_encoded, y_test_encoded, label_encoder)
    """
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)
    
    return y_train_encoded, y_test_encoded, le


def save_data(X, y, filename_prefix, data_path='../data/processed/'):
    """
    Save data to CSV files
    
    Args:
        X: Features DataFrame
        y: Target Series
        filename_prefix: Prefix for saved files
        data_path: Path to save data
    """
    os.makedirs(data_path, exist_ok=True)
    
    X.to_csv(f'{data_path}{filename_prefix}_features.csv', index=False)
    y.to_csv(f'{data_path}{filename_prefix}_target.csv', index=False)


def load_trained_model(model_name, feature_set):
    """
    Load a trained model from pickle file
    
    Args:
        model_name (str): Name of the model
        feature_set (str): Feature set used for training
    
    Returns:
        Trained model object
    """
    import pickle
    
    model_filename = f'../models/trained_models/{model_name}_{feature_set}.pkl'
    
    with open(model_filename, 'rb') as f:
        model = pickle.load(f)
    
    return model


def get_data_info(X, y):
    """
    Get basic information about the dataset
    
    Args:
        X: Features DataFrame
        y: Target Series
    
    Returns:
        dict: Dataset information
    """
    info = {
        'shape': X.shape,
        'features': list(X.columns),
        'target_classes': y.unique().tolist(),
        'class_distribution': y.value_counts().to_dict(),
        'missing_values': X.isnull().sum().sum(),
        'data_types': X.dtypes.value_counts().to_dict()
    }
    
    return info
