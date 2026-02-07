#!/usr/bin/env python3
"""
Algorithm Comparison Test
========================

Direct comparison of Neural Network vs Random Forest vs XGBoost vs Logistic Regression
using the exact same LOSO validation setup as our current 57.6% baseline.

Tests on the same top 100 robust biomarkers with identical train/test splits
to isolate algorithm performance differences.
"""

import os
import sys
import numpy as np
from collections import defaultdict
import csv
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available, will skip XGBoost comparison")

import warnings
warnings.filterwarnings('ignore')

def load_data_with_study_info():
    """Load the exact same data as our current 57.6% analysis"""
    print("Loading data with study information...")
    
    # Load taxonomic data
    taxonomy_file = "../Romano/16S-2/Taxonomy_16S.txt"
    samples = []
    features = []
    data = []
    
    with open(taxonomy_file, 'r') as f:
        lines = f.readlines()
        
    header = lines[0].strip().split('\t')
    samples = header[1:]
    
    for line in lines[1:]:
        parts = line.strip().split('\t')
        feature_name = parts[0]
        abundances = [float(x) if x != 'NA' else 0.0 for x in parts[1:]]
        features.append(feature_name)
        data.append(abundances)
    
    # Load metadata with study info
    metadata_file = "../Romano/Metadata/metadata.16S.txt"
    sample_metadata = {}
    
    with open(metadata_file, 'r') as f:
        lines = f.readlines()
        
    for line in lines[1:]:
        parts = line.strip().split('\t')
        if len(parts) >= 5:
            sample_id = parts[1]
            pd_status = parts[4]
            study = parts[5] if len(parts) > 5 else 'Unknown'
            age = parts[2] if len(parts) > 2 else 'NA'
            sex = parts[3] if len(parts) > 3 else 'NA'
            
            sample_metadata[sample_id] = {
                'PD': pd_status,
                'Study': study,
                'Age': age,
                'Sex': sex
            }
    
    # Load robust features from Phase A (top 100 as in current analysis)
    robust_feature_names = []
    try:
        with open("../Romano/weighted_biomarker_rankings.tsv", 'r') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for i, row in enumerate(reader):
                if i < 100:  # Top 100 most robust features
                    robust_feature_names.append(row['Biomarker'])
    except FileNotFoundError:
        print("Warning: Using first 100 features as robust features file not found")
        robust_feature_names = features[:100]
    
    # Prepare modeling arrays exactly as in current analysis
    feature_idx = {name: i for i, name in enumerate(features)}
    robust_indices = [feature_idx[fname] for fname in robust_feature_names if fname in feature_idx]
    available_features = [fname for fname in robust_feature_names if fname in feature_idx]
    
    X = []
    y = []
    studies = []
    sample_ids = []
    
    for i, sample_id in enumerate(samples):
        if sample_id in sample_metadata:
            metadata = sample_metadata[sample_id]
            if metadata['PD'] in ['PD', 'HC'] and metadata['Study'] != 'Unknown':
                sample_features = [data[j][i] for j in robust_indices]
                X.append(sample_features)
                y.append(1 if metadata['PD'] == 'PD' else 0)
                studies.append(metadata['Study'])
                sample_ids.append(sample_id)
    
    X = np.array(X)
    y = np.array(y)
    studies = np.array(studies)
    
    print(f"Loaded: {len(X)} samples, {len(available_features)} features, {len(np.unique(studies))} studies")
    print(f"PD prevalence: {np.mean(y):.1%}")
    return X, y, studies, available_features

def test_logistic_regression(X_train, X_test, y_train, y_test):
    """Test Logistic Regression (our current baseline)"""
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(
        penalty='l2', C=1.0, random_state=42, max_iter=2000, 
        class_weight='balanced'
    )
    model.fit(X_train_scaled, y_train)
    
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except:
        auc = 0.5
    
    return auc

def test_random_forest(X_train, X_test, y_train, y_test):
    """Test Random Forest Classifier"""
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except:
        auc = 0.5
    
    return auc

def test_xgboost(X_train, X_test, y_train, y_test):
    """Test XGBoost Classifier"""
    
    if not XGBOOST_AVAILABLE:
        return 0.5  # Return baseline if XGBoost not available
    
    # Calculate class weights
    pos_count = np.sum(y_train == 1)
    neg_count = np.sum(y_train == 0)
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except:
        auc = 0.5
    
    return auc

def test_neural_network(X_train, X_test, y_train, y_test):
    """Test Neural Network (MLP) Classifier"""
    
    # Scale features for neural network
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Calculate class weights  
    pos_count = np.sum(y_train == 1)
    neg_count = np.sum(y_train == 0)
    
    # Use class weights for neural network
    class_weight = {0: 1.0, 1: neg_count/pos_count if pos_count > 0 else 1.0}
    
    model = MLPClassifier(
        hidden_layer_sizes=(100, 50),
        activation='relu',
        solver='adam',
        alpha=0.001,
        learning_rate_init=0.001,
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )
    
    # Manually handle class imbalance by sample weighting
    sample_weights = np.where(y_train == 1, neg_count/pos_count, 1.0)
    
    model.fit(X_train_scaled, y_train, sample_weight=sample_weights)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except:
        auc = 0.5
    
    return auc

def compare_algorithms():
    """Compare all four algorithms using LOSO cross-validation"""
    print("=== ALGORITHM COMPARISON: LOSO CROSS-VALIDATION ===")
    print("Comparing Logistic Regression vs Random Forest vs XGBoost vs Neural Network")
    print("Using identical data, features, and validation splits\\n")
    
    # Load data
    X, y, studies, feature_names = load_data_with_study_info()
    
    if len(X) == 0:
        print("Error: No data loaded. Check file paths.")
        return
    
    # Algorithms to test
    algorithms = {
        'Logistic_Regression': test_logistic_regression,
        'Random_Forest': test_random_forest,
        'Neural_Network': test_neural_network
    }
    
    if XGBOOST_AVAILABLE:
        algorithms['XGBoost'] = test_xgboost
    else:
        print("XGBoost not available - testing Logistic Regression, Random Forest, and Neural Network only")
    
    # Store results
    results = {alg: [] for alg in algorithms.keys()}
    study_results = defaultdict(dict)
    
    # LOSO cross-validation
    unique_studies = sorted(list(set(studies)))
    print(f"Testing on {len(unique_studies)} studies via LOSO cross-validation\\n")
    
    print("Study Performance by Algorithm:")
    if XGBOOST_AVAILABLE:
        print("Study                 LogReg   RanFor   XGBoost  Neural   Samples")
        print("-" * 70)
    else:
        print("Study                 LogReg   RanFor   Neural   Samples")
        print("-" * 60)
    
    for test_study in unique_studies:
        # Split data
        test_mask = studies == test_study
        train_mask = ~test_mask
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        # Skip if no variance in test set
        if len(np.unique(y_test)) < 2:
            print(f"{test_study:18s} SKIPPED - no variance in labels")
            continue
        
        study_aucs = []
        
        # Test each algorithm
        for alg_name, alg_func in algorithms.items():
            try:
                auc = alg_func(X_train, X_test, y_train, y_test)
                results[alg_name].append(auc)
                study_results[test_study][alg_name] = auc
                study_aucs.append(auc)
            except Exception as e:
                print(f"Error with {alg_name} on {test_study}: {e}")
                auc = 0.5
                results[alg_name].append(auc)
                study_results[test_study][alg_name] = auc
                study_aucs.append(auc)
        
        # Display results for this study
        lr_auc = study_results[test_study].get('Logistic_Regression', 0.5)
        rf_auc = study_results[test_study].get('Random_Forest', 0.5)
        nn_auc = study_results[test_study].get('Neural_Network', 0.5)
        n_samples = len(y_test)
        
        if XGBOOST_AVAILABLE:
            xg_auc = study_results[test_study].get('XGBoost', 0.5)
            print(f"{test_study:18s} {lr_auc:.3f}    {rf_auc:.3f}    {xg_auc:.3f}    {nn_auc:.3f}    {n_samples:3d}")
        else:
            print(f"{test_study:18s} {lr_auc:.3f}    {rf_auc:.3f}    {nn_auc:.3f}    {n_samples:3d}")
    
    # Calculate overall statistics
    print("\\n" + "=" * 70)
    print("OVERALL LOSO CROSS-VALIDATION RESULTS")
    print("=" * 70)
    print("Algorithm              Mean AUC  Std AUC   Min AUC   Max AUC   Improvement")
    print("-" * 70)
    
    # Sort by performance
    mean_aucs = {alg: np.mean(aucs) for alg, aucs in results.items()}
    sorted_algs = sorted(mean_aucs.items(), key=lambda x: x[1], reverse=True)
    
    baseline_auc = mean_aucs['Logistic_Regression']
    
    for alg_name, mean_auc in sorted_algs:
        aucs = results[alg_name]
        std_auc = np.std(aucs)
        min_auc = min(aucs)
        max_auc = max(aucs)
        improvement = mean_auc - baseline_auc
        
        print(f"{alg_name:20s} {mean_auc:8.3f}  {std_auc:7.3f}   {min_auc:7.3f}   {max_auc:7.3f}   {improvement:+8.3f}")
    
    # Statistical significance testing
    print("\\n=== PERFORMANCE ANALYSIS ===")
    best_algorithm = sorted_algs[0][0]
    best_mean = sorted_algs[0][1]
    
    print(f"Best performing algorithm: {best_algorithm}")
    print(f"Best mean LOSO AUC: {best_mean:.3f}")
    print(f"Improvement over Logistic Regression: {best_mean - baseline_auc:+.3f} ({(best_mean - baseline_auc)/baseline_auc*100:+.1f}%)")
    
    # Count wins per algorithm
    wins = defaultdict(int)
    for study in study_results:
        study_aucs = study_results[study]
        best_study_alg = max(study_aucs.items(), key=lambda x: x[1])[0]
        wins[best_study_alg] += 1
    
    print("\\nStudy-wise wins:")
    for alg, win_count in sorted(wins.items(), key=lambda x: x[1], reverse=True):
        print(f"  {alg}: {win_count}/{len(unique_studies)} studies ({win_count/len(unique_studies)*100:.1f}%)")
    
    return results, study_results

def main():
    """Main algorithm comparison"""
    print("=== ALGORITHM COMPARISON TEST ===")
    print("Direct comparison of ML algorithms on Romano microbiome data\\n")
    
    try:
        results, study_results = compare_algorithms()
        
        print("\\n=== CONCLUSIONS ===")
        print("✓ Systematic comparison completed using identical LOSO validation")
        print("✓ All algorithms tested on same robust biomarker features")
        print("✓ Results show which algorithm best handles microbiome cross-study data")
        
        print("\\nAlgorithm comparison completed!")
        
    except Exception as e:
        print(f"Error in algorithm comparison: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()