"""
Visualization utilities for Iris Classification project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')


class DataVisualizer:
    """Class for creating data visualizations"""
    
    def __init__(self, style='seaborn-v0_8'):
        plt.style.use(style)
        sns.set_palette("husl")
    
    def plot_feature_distributions(self, X, y, feature_names, save_path=None):
        """
        Plot distributions of features by class
        
        Args:
            X: Features DataFrame
            y: Target Series
            feature_names: List of feature names
            save_path (str): Path to save the plot
        """
        n_features = len(feature_names)
        n_cols = 2
        n_rows = (n_features + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        colors = ['lightcoral', 'lightblue', 'lightgreen']
        class_names = y.unique()
        
        for i, feature in enumerate(feature_names):
            for j, class_name in enumerate(class_names):
                class_data = X[y == class_name][feature]
                axes[i].hist(class_data, alpha=0.7, label=class_name, 
                           color=colors[j], bins=15)
            
            axes[i].set_title(f'{feature} Distribution by Class')
            axes[i].set_xlabel(feature)
            axes[i].set_ylabel('Frequency')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_correlation_heatmap(self, X, title="Feature Correlation Matrix", save_path=None):
        """
        Plot correlation heatmap of features
        
        Args:
            X: Features DataFrame
            title (str): Plot title
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(10, 8))
        
        corr_matrix = X.corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5, 
                   cbar_kws={"shrink": 0.8})
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_pairplot(self, X, y, title="Feature Pairplot", save_path=None):
        """
        Create pairplot of features colored by class
        
        Args:
            X: Features DataFrame
            y: Target Series
            title (str): Plot title
            save_path (str): Path to save the plot
        """
        df = X.copy()
        df['class'] = y
        
        plt.figure(figsize=(12, 10))
        sns.pairplot(df, hue='class', diag_kind='hist', 
                    plot_kws={'alpha': 0.7, 's': 50},
                    diag_kws={'alpha': 0.7, 'bins': 15})
        
        plt.suptitle(title, y=1.02, fontsize=16, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_boxplots_by_class(self, X, y, feature_names, save_path=None):
        """
        Plot boxplots of features by class
        
        Args:
            X: Features DataFrame
            y: Target Series
            feature_names: List of feature names
            save_path (str): Path to save the plot
        """
        n_features = len(feature_names)
        n_cols = 2
        n_rows = (n_features + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        df = X.copy()
        df['class'] = y
        
        for i, feature in enumerate(feature_names):
            sns.boxplot(data=df, x='class', y=feature, ax=axes[i])
            axes[i].set_title(f'{feature} by Class')
            axes[i].set_xlabel('Class')
            axes[i].set_ylabel(feature)
            axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_violin_plots(self, X, y, feature_names, save_path=None):
        """
        Plot violin plots of features by class
        
        Args:
            X: Features DataFrame
            y: Target Series
            feature_names: List of feature names
            save_path (str): Path to save the plot
        """
        n_features = len(feature_names)
        n_cols = 2
        n_rows = (n_features + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        df = X.copy()
        df['class'] = y
        
        for i, feature in enumerate(feature_names):
            sns.violinplot(data=df, x='class', y=feature, ax=axes[i])
            axes[i].set_title(f'{feature} Distribution by Class')
            axes[i].set_xlabel('Class')
            axes[i].set_ylabel(feature)
            axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


class ModelVisualizer:
    """Class for creating model performance visualizations"""
    
    def __init__(self, style='seaborn-v0_8'):
        plt.style.use(style)
        sns.set_palette("husl")
    
    def plot_model_comparison(self, results_df, metric='Test Accuracy', save_path=None):
        """
        Plot comparison of models by metric
        
        Args:
            results_df: DataFrame with model results
            metric (str): Metric to compare
            save_path (str): Path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Model comparison
        model_avg = results_df.groupby('Model')[metric].mean().sort_values(ascending=False)
        model_avg.plot(kind='bar', ax=axes[0], color='skyblue')
        axes[0].set_title(f'Average {metric} by Model')
        axes[0].set_ylabel(metric)
        axes[0].tick_params(axis='x', rotation=45)
        
        # Feature set comparison
        feature_avg = results_df.groupby('Feature Set')[metric].mean().sort_values(ascending=False)
        feature_avg.plot(kind='bar', ax=axes[1], color='lightcoral')
        axes[1].set_title(f'Average {metric} by Feature Set')
        axes[1].set_ylabel(metric)
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_accuracy_heatmap(self, results_df, save_path=None):
        """
        Plot heatmap of accuracy across models and feature sets
        
        Args:
            results_df: DataFrame with model results
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(12, 8))
        
        # Create pivot table
        pivot = results_df.pivot(index='Model', columns='Feature Set', values='Test Accuracy')
        
        sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlOrRd', 
                   cbar_kws={'label': 'Test Accuracy'})
        
        plt.title('Test Accuracy Heatmap', fontsize=16, fontweight='bold')
        plt.xlabel('Feature Set')
        plt.ylabel('Model')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_cv_stability(self, results_df, save_path=None):
        """
        Plot CV stability (standard deviation) across models
        
        Args:
            results_df: DataFrame with model results
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(12, 8))
        
        # Create pivot table for CV std
        pivot = results_df.pivot(index='Model', columns='Feature Set', values='CV Std')
        
        sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlGnBu', 
                   cbar_kws={'label': 'CV Standard Deviation'})
        
        plt.title('CV Stability Heatmap (Lower is Better)', fontsize=16, fontweight='bold')
        plt.xlabel('Feature Set')
        plt.ylabel('Model')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_learning_curves(self, model, X, y, title="Learning Curves", save_path=None):
        """
        Plot learning curves for a model
        
        Args:
            model: Trained model
            X: Features
            y: Target
            title (str): Plot title
            save_path (str): Path to save the plot
        """
        from sklearn.model_selection import learning_curve
        
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=5, n_jobs=-1, 
            train_sizes=np.linspace(0.1, 1.0, 10)
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                        alpha=0.1, color='red')
        
        plt.xlabel('Training Set Size')
        plt.ylabel('Accuracy Score')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def create_interactive_plot(X, y, x_col, y_col, title="Interactive Scatter Plot"):
    """
    Create interactive plotly visualization
    
    Args:
        X: Features DataFrame
        y: Target Series
        x_col (str): Column name for x-axis
        y_col (str): Column name for y-axis
        title (str): Plot title
    
    Returns:
        plotly figure
    """
    df = X.copy()
    df['species'] = y
    
    fig = px.scatter(df, x=x_col, y=y_col, color='species',
                    title=title,
                    color_discrete_map={
                        'setosa': 'red', 
                        'versicolor': 'blue', 
                        'virginica': 'green'
                    })
    
    return fig


def save_all_plots(visualizer, X, y, feature_names, save_dir='../reports/figures/'):
    """
    Save all common plots to files
    
    Args:
        visualizer: DataVisualizer instance
        X: Features DataFrame
        y: Target Series
        feature_names: List of feature names
        save_dir (str): Directory to save plots
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    # Save different types of plots
    visualizer.plot_feature_distributions(
        X, y, feature_names, 
        save_path=f'{save_dir}feature_distributions.png'
    )
    
    visualizer.plot_correlation_heatmap(
        X, 
        save_path=f'{save_dir}correlation_heatmap.png'
    )
    
    visualizer.plot_pairplot(
        X, y, 
        save_path=f'{save_dir}pairplot.png'
    )
    
    visualizer.plot_boxplots_by_class(
        X, y, feature_names, 
        save_path=f'{save_dir}boxplots_by_class.png'
    )
    
    visualizer.plot_violin_plots(
        X, y, feature_names, 
        save_path=f'{save_dir}violin_plots.png'
    )
    
    print(f"All plots saved to: {save_dir}")
