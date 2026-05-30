import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

def extract_engineered_features(X_waveforms):
    """
    Extracts statistical features from raw 4-channel IoMT waveforms for traditional ML.
    Safely handles math overflows and flatline signals.
    """
    print("Extracting engineered features for ML baselines...")
    num_samples = X_waveforms.shape[0]
    num_channels = X_waveforms.shape[1]
    
    # 1. CRITICAL FIX: Cast to float64 to prevent overflow during power/square math!
    X_waveforms = X_waveforms.astype(np.float64)
    
    features = np.zeros((num_samples, num_channels * 7))
    
    for i in range(num_samples):
        for c in range(num_channels):
            channel_data = X_waveforms[i, c, :]
            
            f_mean = np.mean(channel_data)
            f_std = np.std(channel_data)
            f_max = np.max(channel_data)
            f_min = np.min(channel_data)
            
            # 2. CRITICAL FIX: Flatline protection (Divide by zero prevention)
            # If standard deviation is extremely close to 0, it's a flatline.
            if f_std < 1e-6:
                f_skew = 0.0
                f_kurt = 0.0
            else:
                f_skew = skew(channel_data, nan_policy='omit')
                f_kurt = kurtosis(channel_data, nan_policy='omit')
                
            zero_crossings = np.where(np.diff(np.sign(channel_data)))[0]
            f_zcr = len(zero_crossings) / len(channel_data)
            
            idx = c * 7
            features[i, idx:idx+7] = [f_mean, f_std, f_max, f_min, f_skew, f_kurt, f_zcr]
            
    # 3. CRITICAL FIX: Hard-cap any remaining Infinities before Scikit-Learn sees them
    # Replace NaN with 0, and clip Infinities to a large but safe finite number.
    features = np.nan_to_num(features, nan=0.0, posinf=999999.0, neginf=-999999.0)
    
    return features

def calculate_custom_score(y_true, y_pred):
    """
    Calculates the custom PhysioNet score with the 5x penalty for False Negatives.
    Score = TP / (TP + FP + 5 * FN)
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    denominator = tp + fp + (5 * fn)
    if denominator == 0:
        return 0.0
    
    score = tp / denominator
    return score, tn, fp, fn, tp

def run_ml_baselines(X_train, y_train, X_test, y_test):
    """
    Trains and evaluates SVM and Random Forest on the engineered features.
    """
    # 1. Extract Features
    X_train_features = extract_engineered_features(X_train)
    X_test_features = extract_engineered_features(X_test)
    
    # 2. Scale Features (Crucial for SVM)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_features)
    X_test_scaled = scaler.transform(X_test_features)
    
    # ==========================================
    # Model 1: Random Forest
    # ==========================================
    print("\n--- Training Random Forest ---")
    # Using class_weight='balanced' to handle the VTaC class imbalance
    rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    rf_preds = rf_model.predict(X_test_scaled)
    
    rf_score, rf_tn, rf_fp, rf_fn, rf_tp = calculate_custom_score(y_test, rf_preds)
    print("Random Forest Results:")
    print(classification_report(y_test, rf_preds))
    print(f"Confusion Matrix (TN, FP, FN, TP): {rf_tn}, {rf_fp}, {rf_fn}, {rf_tp}")
    print(f"Custom Clinical Score (5x Penalty): {rf_score * 100:.2f}%\n")
    
    # ==========================================
    # Model 2: Support Vector Machine (SVM)
    # ==========================================
    print("--- Training SVM (RBF Kernel) ---")
    # class_weight='balanced' acts similarly to your pos_weight=10.0 in PyTorch
    svm_model = SVC(kernel='rbf', class_weight='balanced', random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    svm_preds = svm_model.predict(X_test_scaled)
    
    svm_score, svm_tn, svm_fp, svm_fn, svm_tp = calculate_custom_score(y_test, svm_preds)
    print("SVM Results:")
    print(classification_report(y_test, svm_preds))
    print(f"Confusion Matrix (TN, FP, FN, TP): {svm_tn}, {svm_fp}, {svm_fn}, {svm_tp}")
    print(f"Custom Clinical Score (5x Penalty): {svm_score * 100:.2f}%\n")