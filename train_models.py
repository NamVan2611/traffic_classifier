"""
Training script for traffic classification models.
Trains SVM, Decision Tree, and ANN models and evaluates their performance.
"""

import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns

from utils import (
    load_data, preprocess_data, split_data, 
    evaluate_model, plot_confusion_matrix, plot_data_distribution,
    save_model
)


def train_svm(X_train, y_train, random_state=42):
    """
    Train Support Vector Machine model.
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training labels
    random_state : int
        Random seed
    
    Returns:
    --------
    sklearn.svm.SVC
        Trained SVM model
    """
    print("Training SVM model...")
    model = SVC(kernel='rbf', random_state=random_state, probability=True)
    model.fit(X_train, y_train)
    return model


def train_decision_tree(X_train, y_train, random_state=42):
    """
    Train Decision Tree model.
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training labels
    random_state : int
        Random seed
    
    Returns:
    --------
    sklearn.tree.DecisionTreeClassifier
        Trained Decision Tree model
    """
    print("Training Decision Tree model...")
    model = DecisionTreeClassifier(random_state=random_state, max_depth=10)
    model.fit(X_train, y_train)
    return model


def train_ann(X_train, y_train, random_state=42):
    """
    Train Artificial Neural Network (MLPClassifier) model.
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training labels
    random_state : int
        Random seed
    
    Returns:
    --------
    sklearn.neural_network.MLPClassifier
        Trained ANN model
    """
    print("Training ANN (MLPClassifier) model...")
    model = MLPClassifier(
        hidden_layer_sizes=(100, 50),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.1
    )
    model.fit(X_train, y_train)
    return model


def train_all_models(data_path='data/traffic_data.csv'):
    """
    Train all three models and evaluate their performance.
    
    Parameters:
    -----------
    data_path : str
        Path to the training data CSV file
    
    Returns:
    --------
    dict
        Dictionary containing trained models, scaler, and evaluation results
    """
    # Load and preprocess data
    print("Loading data...")
    df = load_data(data_path)
    print(f"Loaded {len(df)} samples")
    
    # Plot data distribution
    print("Plotting data distribution...")
    plot_data_distribution(df, save_path='report/data_distribution.png')
    
    # Preprocess data
    X, y, scaler = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Train models
    models = {}
    evaluation_results = {}
    
    # Train SVM
    svm_model = train_svm(X_train, y_train)
    models['SVM'] = svm_model
    y_pred_svm = svm_model.predict(X_test)
    evaluation_results['SVM'] = evaluate_model(y_test, y_pred_svm, 'SVM')
    save_model(svm_model, scaler, 'SVM')
    
    # Train Decision Tree
    dt_model = train_decision_tree(X_train, y_train)
    models['DecisionTree'] = dt_model
    y_pred_dt = dt_model.predict(X_test)
    evaluation_results['DecisionTree'] = evaluate_model(y_test, y_pred_dt, 'DecisionTree')
    save_model(dt_model, scaler, 'DecisionTree')
    
    # Train ANN
    ann_model = train_ann(X_train, y_train)
    models['ANN'] = ann_model
    y_pred_ann = ann_model.predict(X_test)
    evaluation_results['ANN'] = evaluate_model(y_test, y_pred_ann, 'ANN')
    save_model(ann_model, scaler, 'ANN')
    
    # Plot confusion matrices
    print("\nGenerating confusion matrices...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, (model_name, results) in enumerate(evaluation_results.items()):
        cm = results['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['Bình thường', 'Ùn tắc nhẹ', 'Ùn tắc nặng'],
                   yticklabels=['Bình thường', 'Ùn tắc nhẹ', 'Ùn tắc nặng'])
        axes[idx].set_title(f'{model_name}\nAccuracy: {results["accuracy"]:.4f}\nF1: {results["f1_score"]:.4f}')
        axes[idx].set_ylabel('Nhãn thực tế')
        axes[idx].set_xlabel('Nhãn dự đoán')
    
    plt.tight_layout()
    plt.savefig('report/confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("Confusion matrices saved to report/confusion_matrices.png")
    
    # Print evaluation results
    print("\n" + "="*60)
    print("KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH")
    print("="*60)
    for model_name, results in evaluation_results.items():
        print(f"\n{model_name}:")
        print(f"  Accuracy: {results['accuracy']:.4f}")
        print(f"  F1-Score: {results['f1_score']:.4f}")
        print(f"  Confusion Matrix:")
        print(f"    {results['confusion_matrix']}")
    
    # Generate PDF report
    
    return {
        'models': models,
        'scaler': scaler,
        'evaluation_results': evaluation_results,
        'X_test': X_test,
        'y_test': y_test
    }


if __name__ == '__main__':
    # Train all models
    results = train_all_models()
    print("\nTraining completed successfully!")

