"""Script to generate sample traffic data."""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import generate_synthetic_data

if __name__ == '__main__':
    print("Generating synthetic traffic data...")
    data = generate_synthetic_data(n_samples=1000, save_path='data/traffic_data.csv')
    print(f"[OK] Generated {len(data)} samples")
    print(f"Data distribution:")
    print(data['traffic_status'].value_counts().sort_index())
    print(f"\nData saved to: data/traffic_data.csv")

