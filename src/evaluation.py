"""
Model evaluation utilities for Iris Classification project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Class for evaluating machine learning models"""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_model(self, y_true, y_pred, model_name, feature_set):
        """
        Evaluate a single model
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name (str): Name of the model
            feature_set (str): Feature set used
        
        Returns:
            dict: Evaluation metrics
        """
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        
        result = {
            'model_name': model_name,
            'feature_set': feature_set,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': report
        }
        
        self.results[f"{model_name}_{feature_set}"] = result
        return result
    
    def plot_confusion_matrix(self, cm, class_names, model_name, feature_set, save_path=None):
        """
        Plot confusion matrix
        
        Args:
            cm: Confusion matrix
            class_names: List of class names
            model_name (str): Name of the model
            feature_set (str): Feature set used
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {model_name} ({feature_set})')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_metrics_comparison(self, results_list, metric='accuracy', save_path=None):
        """
        Plot comparison of metrics across models
        
        Args:
            results_list: List of evaluation results
            metric (str): Metric to compare
            save_path (str): Path to save the plot
        """
        # Extract data for plotting
        models = [r['model_name'] for r in results_list]
        feature_sets = [r['feature_set'] for r in results_list]
        values = [r[metric] for r in results_list]
        
        # Create DataFrame for easier plotting
        df = pd.DataFrame({
            'Model': models,
            'Feature Set': feature_sets,
            metric.title(): values
        })
        
        # Create pivot table for heatmap
        pivot = df.pivot(index='Model', columns='Feature Set', values=metric.title())
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlOrRd')
        plt.title(f'{metric.title()} Comparison Across Models and Feature Sets')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_roc_curves(self, y_true, y_scores, class_names, model_name, feature_set, save_path=None):
        """
        Plot ROC curves for multi-class classification
        
        Args:
            y_true: True labels
            y_scores: Predicted probabilities
            class_names: List of class names
            model_name (str): Name of the model
            feature_set (str): Feature set used
            save_path (str): Path to save the plot
        """
        # Binarize the output
        y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
        
        # Compute ROC curve and ROC area for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(len(class_names)):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_scores[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Compute micro-average ROC curve and ROC area
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_scores.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Plot ROC curves
        plt.figure(figsize=(10, 8))
        
        # Plot individual class ROC curves
        colors = ['blue', 'red', 'green']
        for i, color in zip(range(len(class_names)), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
        
        # Plot micro-average ROC curve
        plt.plot(fpr["micro"], tpr["micro"], color='deeppink', linestyle='--', lw=2,
                label=f'Micro-average (AUC = {roc_auc["micro"]:.2f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curves - {model_name} ({feature_set})')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_evaluation_report(self, results_list, save_path=None):
        """
        Generate comprehensive evaluation report
        
        Args:
            results_list: List of evaluation results
            save_path (str): Path to save the report
        """
        report = []
        
        for result in results_list:
            model_info = f"\n{'='*60}\n"
            model_info += f"MODEL: {result['model_name']} - {result['feature_set']}\n"
            model_info += f"{'='*60}\n"
            
            # Basic metrics
            model_info += f"Accuracy:  {result['accuracy']:.4f}\n"
            model_info += f"Precision: {result['precision']:.4f}\n"
            model_info += f"Recall:    {result['recall']:.4f}\n"
            model_info += f"F1-Score:  {result['f1_score']:.4f}\n\n"
            
            # Classification report
            model_info += "Classification Report:\n"
            model_info += "-" * 40 + "\n"
            
            report_df = pd.DataFrame(result['classification_report']).transpose()
            model_info += report_df.to_string()
            model_info += "\n\n"
            
            report.append(model_info)
        
        full_report = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(full_report)
            print(f"Evaluation report saved to: {save_path}")
        
        return full_report
    
    def get_best_model(self, results_list, metric='accuracy'):
        """
        Get the best performing model based on a metric
        
        Args:
            results_list: List of evaluation results
            metric (str): Metric to use for comparison
        
        Returns:
            dict: Best model result
        """
        best_result = max(results_list, key=lambda x: x[metric])
        return best_result
    
    def compare_models(self, results_list):
        """
        Compare all models and return summary
        
        Args:
            results_list: List of evaluation results
        
        Returns:
            pd.DataFrame: Comparison summary
        """
        comparison_data = []
        
        for result in results_list:
            comparison_data.append({
                'Model': result['model_name'],
                'Feature Set': result['feature_set'],
                'Accuracy': result['accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1-Score': result['f1_score']
            })
        
        df = pd.DataFrame(comparison_data)
        return df.sort_values('Accuracy', ascending=False)


def calculate_additional_metrics(y_true, y_pred, y_scores=None):
    """
    Calculate additional evaluation metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_scores: Predicted probabilities (optional)
    
    Returns:
        dict: Additional metrics
    """
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro')
    metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted')
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro')
    metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted')
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro')
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted')
    
    # Confusion matrix
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
    
    # Additional metrics if probabilities are available
    if y_scores is not None:
        # Average precision score
        metrics['average_precision'] = average_precision_score(
            label_binarize(y_true, classes=range(len(np.unique(y_true)))), 
            y_scores, average='macro'
        )
    
    return metrics
