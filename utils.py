"""
Utilities module for traffic classification project.
Contains functions for data loading, preprocessing, visualization, and reporting.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import joblib
import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
import io


def generate_synthetic_data(n_samples=1000, save_path='data/traffic_data.csv'):
    """
    Generate synthetic traffic data for training.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    save_path : str
        Path to save the generated data
    
    Returns:
    --------
    pd.DataFrame
        Generated traffic data
    """
    np.random.seed(42)
    
    # Generate speed and density data
    speeds = []
    densities = []
    labels = []
    
    for _ in range(n_samples):
        # Normal traffic: high speed (40-80 km/h), low density (0-20 veh/km)
        if np.random.random() < 0.4:
            speed = np.random.uniform(40, 80)
            density = np.random.uniform(0, 20)
            label = 0  # Bình thường
        
        # Light congestion: medium speed (20-40 km/h), medium density (20-40 veh/km)
        elif np.random.random() < 0.7:
            speed = np.random.uniform(20, 40)
            density = np.random.uniform(20, 40)
            label = 1  # Ùn tắc nhẹ
        
        # Heavy congestion: low speed (0-20 km/h), high density (40-80 veh/km)
        else:
            speed = np.random.uniform(0, 20)
            density = np.random.uniform(40, 80)
            label = 2  # Ùn tắc nặng
        
        speeds.append(speed)
        densities.append(density)
        labels.append(label)
    
    # Add some noise to make it more realistic
    speeds = np.array(speeds) + np.random.normal(0, 3, n_samples)
    densities = np.array(densities) + np.random.normal(0, 2, n_samples)
    
    # Ensure values are within valid ranges
    speeds = np.clip(speeds, 0, 100)
    densities = np.clip(densities, 0, 100)
    
    data = pd.DataFrame({
        'speed_kmh': speeds,
        'density_veh_per_km': densities,
        'traffic_status': labels
    })
    
    # Save to CSV
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    data.to_csv(save_path, index=False)
    
    return data


def load_data(file_path='data/traffic_data.csv'):
    """
    Load traffic data from CSV file.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
    
    Returns:
    --------
    pd.DataFrame
        Loaded traffic data
    """
    if not os.path.exists(file_path):
        print(f"File {file_path} not found. Generating synthetic data...")
        return generate_synthetic_data(save_path=file_path)
    
    return pd.read_csv(file_path)


def preprocess_data(df):
    """
    Preprocess data for machine learning.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with columns: speed_kmh, density_veh_per_km, traffic_status
    
    Returns:
    --------
    tuple
        X (features), y (labels), scaler
    """
    # Extract features and labels
    X = df[['speed_kmh', 'density_veh_per_km']].values
    y = df['traffic_status'].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    
    Parameters:
    -----------
    X : np.array
        Features
    y : np.array
        Labels
    test_size : float
        Proportion of test set
    random_state : int
        Random seed
    
    Returns:
    --------
    tuple
        X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def evaluate_model(y_true, y_pred, model_name='Model'):
    """
    Evaluate model performance.
    
    Parameters:
    -----------
    y_true : np.array
        True labels
    y_pred : np.array
        Predicted labels
    model_name : str
        Name of the model
    
    Returns:
    --------
    dict
        Dictionary containing evaluation metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': classification_report(y_true, y_pred, 
                                                      target_names=['Bình thường', 'Ùn tắc nhẹ', 'Ùn tắc nặng'])
    }


def plot_confusion_matrix(cm, labels=['Bình thường', 'Ùn tắc nhẹ', 'Ùn tắc nặng'], 
                          title='Confusion Matrix', save_path=None):
    """
    Plot confusion matrix as heatmap.
    
    Parameters:
    -----------
    cm : np.array
        Confusion matrix
    labels : list
        Class labels
    title : str
        Plot title
    save_path : str
        Path to save the plot (optional)
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('Nhãn thực tế', fontsize=12)
    plt.xlabel('Nhãn dự đoán', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return plt.gcf()


def plot_data_distribution(df, save_path=None):
    """
    Plot data distribution by traffic status.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Traffic data
    save_path : str
        Path to save the plot (optional)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    status_labels = {0: 'Bình thường', 1: 'Ùn tắc nhẹ', 2: 'Ùn tắc nặng'}
    colors_map = {0: 'green', 1: 'orange', 2: 'red'}
    
    for status in [0, 1, 2]:
        data = df[df['traffic_status'] == status]
        ax.scatter(data['density_veh_per_km'], data['speed_kmh'], 
                  label=status_labels[status], alpha=0.6, s=50,
                  c=colors_map[status])
    
    ax.set_xlabel('Mật độ xe (xe/km)', fontsize=12)
    ax.set_ylabel('Tốc độ (km/h)', fontsize=12)
    ax.set_title('Phân bố dữ liệu theo trạng thái giao thông', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def save_model(model, scaler, model_name, save_dir='models'):
    """
    Save trained model and scaler.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    scaler : sklearn scaler
        Fitted scaler
    model_name : str
        Name of the model
    save_dir : str
        Directory to save the model
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model_path = os.path.join(save_dir, f'{model_name}_model.pkl')
    scaler_path = os.path.join(save_dir, f'{model_name}_scaler.pkl')
    
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    
    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")


def load_model(model_name, model_dir='models'):
    """
    Load trained model and scaler.
    
    Parameters:
    -----------
    model_name : str
        Name of the model
    model_dir : str
        Directory containing the models
    
    Returns:
    --------
    tuple
        model, scaler
    """
    model_path = os.path.join(model_dir, f'{model_name}_model.pkl')
    scaler_path = os.path.join(model_dir, f'{model_name}_scaler.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Model or scaler not found for {model_name}")
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    return model, scaler


def export_results_to_excel(results_dict, save_path='report/traffic_results.xlsx'):
    """
    Export classification results to Excel file.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary containing results (predictions, probabilities, etc.)
    save_path : str
        Path to save the Excel file
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Create DataFrame from results
    df = pd.DataFrame(results_dict)
    
    # Write to Excel
    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Kết quả phân loại', index=False)
    
    print(f"Results exported to {save_path}")

