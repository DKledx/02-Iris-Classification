"""
Model definitions and training utilities for Iris Classification project
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os


class ModelTrainer:
    """Class for training and managing machine learning models"""
    
    def __init__(self):
        self.models = {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'knn': KNeighborsClassifier(n_neighbors=3),
            'svm': SVC(random_state=42),
            'decision_tree': DecisionTreeClassifier(random_state=42),
            'random_forest': RandomForestClassifier(random_state=42, n_estimators=100)
        }
        self.trained_models = {}
        self.results = {}
    
    def train_model(self, model_name, X_train, y_train, X_test, y_test, feature_set):
        """
        Train a specific model
        
        Args:
            model_name (str): Name of the model to train
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            feature_set (str): Name of the feature set
        
        Returns:
            dict: Training results
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
        
        model = self.models[model_name]
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        # Store results
        result = {
            'model': model,
            'model_name': model_name,
            'feature_set': feature_set,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'y_train_pred': y_train_pred,
            'y_test_pred': y_test_pred,
            'y_train_true': y_train,
            'y_test_true': y_test
        }
        
        self.trained_models[f"{model_name}_{feature_set}"] = model
        self.results[f"{model_name}_{feature_set}"] = result
        
        return result
    
    def train_all_models(self, feature_sets):
        """
        Train all models on all feature sets
        
        Args:
            feature_sets (dict): Dictionary with feature set names as keys and 
                               (X_train, y_train, X_test, y_test) tuples as values
        
        Returns:
            list: List of all training results
        """
        all_results = []
        
        for model_name in self.models.keys():
            for feature_set_name, (X_train, y_train, X_test, y_test) in feature_sets.items():
                result = self.train_model(model_name, X_train, y_train, X_test, y_test, feature_set_name)
                all_results.append(result)
        
        return all_results
    
    def hyperparameter_tuning(self, model_name, X_train, y_train, param_grid, cv=5):
        """
        Perform hyperparameter tuning using GridSearchCV
        
        Args:
            model_name (str): Name of the model
            X_train: Training features
            y_train: Training target
            param_grid (dict): Parameter grid for tuning
            cv (int): Number of cross-validation folds
        
        Returns:
            dict: Best parameters and score
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        
        grid_search = GridSearchCV(
            model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_model': grid_search.best_estimator_
        }
    
    def save_model(self, model_name, feature_set, model, save_path='../models/trained_models/'):
        """
        Save a trained model to pickle file
        
        Args:
            model_name (str): Name of the model
            feature_set (str): Feature set used
            model: Trained model object
            save_path (str): Path to save the model
        """
        os.makedirs(save_path, exist_ok=True)
        
        filename = f"{model_name}_{feature_set}.pkl"
        filepath = os.path.join(save_path, filename)
        
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        
        print(f"Model saved to: {filepath}")
    
    def load_model(self, model_name, feature_set, load_path='../models/trained_models/'):
        """
        Load a trained model from pickle file
        
        Args:
            model_name (str): Name of the model
            feature_set (str): Feature set used
            load_path (str): Path to load the model from
        
        Returns:
            Trained model object
        """
        filename = f"{model_name}_{feature_set}.pkl"
        filepath = os.path.join(load_path, filename)
        
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        
        return model
    
    def get_results_summary(self):
        """
        Get summary of all training results
        
        Returns:
            pd.DataFrame: Results summary
        """
        if not self.results:
            return pd.DataFrame()
        
        summary_data = []
        for key, result in self.results.items():
            summary_data.append({
                'Model': result['model_name'],
                'Feature Set': result['feature_set'],
                'Train Accuracy': result['train_accuracy'],
                'Test Accuracy': result['test_accuracy'],
                'CV Mean': result['cv_mean'],
                'CV Std': result['cv_std']
            })
        
        return pd.DataFrame(summary_data)


def get_model_hyperparameters():
    """
    Get default hyperparameter grids for tuning
    
    Returns:
        dict: Hyperparameter grids for each model
    """
    param_grids = {
        'logistic_regression': {
            'C': [0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        },
        'knn': {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        },
        'svm': {
            'C': [0.1, 1, 10, 100],
            'kernel': ['linear', 'rbf', 'poly'],
            'gamma': ['scale', 'auto', 0.1, 1]
        },
        'decision_tree': {
            'max_depth': [None, 3, 5, 7, 10],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        'random_forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 5, 10, 15],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    }
    
    return param_grids
