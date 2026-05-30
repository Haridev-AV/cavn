import numpy as np
import torch
import os
from VTaC.training.traditional_baseline import run_ml_baselines

def load_real_data():
    """
    Loads and combines data from all hospitals for baseline comparison.
    """
    hospitals = ['hospital_01', 'hospital_02', 'hospital_03']
    
    all_train_x = []
    all_train_y = []
    all_test_x = []
    all_test_y = []
    
    for hosp in hospitals:
        train_path = os.path.join('data', 'hospitals', hosp, 'train.pt')
        test_path = os.path.join('data', 'hospitals', hosp, 'test.pt')
        
        train_x, train_y, _ = torch.load(train_path)
        test_x, test_y, _ = torch.load(test_path)
        
        all_train_x.append(train_x)
        all_train_y.append(train_y)
        all_test_x.append(test_x)
        all_test_y.append(test_y)
    
    X_train = torch.cat(all_train_x, dim=0)
    y_train = torch.cat(all_train_y, dim=0)
    X_test = torch.cat(all_test_x, dim=0)
    y_test = torch.cat(all_test_y, dim=0)
    
    return X_train, y_train, X_test, y_test

def main():
        
    # Load the combined data from all hospitals
    X_train, y_train, X_test, y_test = load_real_data()
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    print(f"Testing labels shape: {y_test.shape}")
    
    # Convert to numpy for sklearn
    X_train_np = X_train.numpy()
    y_train_np = y_train.numpy()
    X_test_np = X_test.numpy()
    y_test_np = y_test.numpy()
    
    # Run the ML baselines
    run_ml_baselines(X_train_np, y_train_np, X_test_np, y_test_np)

if __name__ == "__main__":
    main()