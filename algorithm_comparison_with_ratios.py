#!/usr/bin/env python3
"""
Algorithm Comparison with Ratio Features
=======================================

Tests Random Forest, Logistic Regression, and Neural Networks with
engineered ratio features based on key biomarker discoveries.

Ratio features capture dysbiosis patterns (depleted beneficial / elevated problematic bacteria)
to improve cross-study generalization beyond the 60.9% Random Forest baseline.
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
import warnings
warnings.filterwarnings('ignore')

def load_data_with_study_info():
    """Load the exact same data as our current analysis"""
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
            
            sample_metadata[sample_id] = {
                'PD': pd_status,
                'Study': study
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
    
    # Prepare modeling arrays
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
    return X, y, studies, available_features

def create_ratio_features(X, feature_names):
    """Create ratio features from key biomarkers identified in our analysis"""
    print("Creating ratio features from key biomarkers...")
    
    # Key biomarkers from our weighted analysis (consistently decreased in PD)
    depleted_biomarkers = [
        'g__Ruthenibacterium',    # Strongest signal (-519.4 weighted evidence)
        'g__Alistipes',           # Second strongest (-412.2 weighted evidence) 
        'g__Akkermansia',         # Gut barrier function (-387.1 weighted evidence)
        'g__Parabacteroides',     # Fiber metabolism (-378.9 weighted evidence)
        'g__Bifidobacterium'      # Probiotic (-321.8 weighted evidence)
    ]
    
    # Biomarkers increased in PD
    elevated_biomarkers = [
        'g__Agathobacter',        # +352.3 weighted evidence
        'g__Ruminococcus_D'       # +313.3 weighted evidence
    ]
    
    # Find indices of available biomarkers
    depleted_indices = []
    elevated_indices = []
    
    for biomarker in depleted_biomarkers:
        if biomarker in feature_names:
            depleted_indices.append(feature_names.index(biomarker))
    
    for biomarker in elevated_biomarkers:
        if biomarker in feature_names:
            elevated_indices.append(feature_names.index(biomarker))
    
    print(f"Found {len(depleted_indices)} depleted and {len(elevated_indices)} elevated key biomarkers")
    
    # Create ratio features
    ratio_features = []
    ratio_names = []
    
    # 1. Ratios between depleted and elevated biomarkers (most informative)
    for i, dep_idx in enumerate(depleted_indices):
        for j, elev_idx in enumerate(elevated_indices):
            dep_name = feature_names[dep_idx].replace('g__', '')
            elev_name = feature_names[elev_idx].replace('g__', '')
            
            # Calculate ratio with pseudocount to avoid division by zero
            ratio = (X[:, dep_idx] + 1e-6) / (X[:, elev_idx] + 1e-6)
            ratio_features.append(ratio)
            ratio_names.append(f"{dep_name}_over_{elev_name}")
    
    # 2. Ratios between depleted biomarkers (co-depletion patterns)
    for i, idx1 in enumerate(depleted_indices[:-1]):
        for j, idx2 in enumerate(depleted_indices[i+1:], i+1):
            bio1_name = feature_names[idx1].replace('g__', '')
            bio2_name = feature_names[idx2].replace('g__', '')
            
            ratio = (X[:, idx1] + 1e-6) / (X[:, idx2] + 1e-6)
            ratio_features.append(ratio)
            ratio_names.append(f"{bio1_name}_over_{bio2_name}")
    
    # 3. Summary features
    # Total beneficial bacteria (sum of depleted biomarkers)
    if depleted_indices:
        beneficial_total = np.sum(X[:, depleted_indices], axis=1)
        ratio_features.append(beneficial_total)
        ratio_names.append("beneficial_bacteria_total")
    
    # Total problematic bacteria (sum of elevated biomarkers)  
    if elevated_indices:
        problematic_total = np.sum(X[:, elevated_indices], axis=1)
        ratio_features.append(problematic_total)
        ratio_names.append("problematic_bacteria_total")
    
    # Beneficial/Problematic ratio (key dysbiosis measure)
    if depleted_indices and elevated_indices:
        dysbiosis_ratio = (beneficial_total + 1e-6) / (problematic_total + 1e-6)
        ratio_features.append(dysbiosis_ratio)
        ratio_names.append("beneficial_over_problematic")
    
    # 4. Diversity-like measures
    # Shannon-like diversity of top biomarkers
    top_biomarkers = depleted_indices + elevated_indices
    if top_biomarkers:
        top_abundances = X[:, top_biomarkers]
        # Normalize to relative abundances
        rel_abundances = top_abundances / (np.sum(top_abundances, axis=1, keepdims=True) + 1e-6)
        # Calculate Shannon diversity
        shannon = -np.sum(rel_abundances * np.log(rel_abundances + 1e-6), axis=1)
        ratio_features.append(shannon)
        ratio_names.append("top_biomarkers_diversity")
    
    # Combine original features with ratio features
    if ratio_features:
        ratio_matrix = np.column_stack(ratio_features)
        X_enhanced = np.column_stack([X, ratio_matrix])
        enhanced_feature_names = list(feature_names) + ratio_names
        
        print(f"Created {len(ratio_features)} ratio features")
        print(f"Total features: {X_enhanced.shape[1]} (original: {X.shape[1]}, ratios: {len(ratio_features)})")
        
        return X_enhanced, enhanced_feature_names
    else:
        print("Warning: No ratio features could be created (key biomarkers not found)")
        return X, feature_names

def test_logistic_regression(X_train, X_test, y_train, y_test, use_ratios=False):
    """Test Logistic Regression"""
    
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

def test_random_forest(X_train, X_test, y_train, y_test, use_ratios=False):
    """Test Random Forest Classifier"""
    
    # Adjust parameters slightly for ratio features
    if use_ratios:
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_split=5,  # Slightly more conservative with more features
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
    else:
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

def test_neural_network(X_train, X_test, y_train, y_test, use_ratios=False):
    """Test Neural Network (MLP) Classifier"""
    
    # Scale features for neural network
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Adjust architecture for ratio features
    if use_ratios and X_train.shape[1] > 120:
        hidden_layers = (150, 75)  # Larger network for more features
        alpha = 0.01  # More regularization
    else:
        hidden_layers = (100, 50)
        alpha = 0.001
    
    # Calculate sample weights for class imbalance
    pos_count = np.sum(y_train == 1)
    neg_count = np.sum(y_train == 0)
    sample_weights = np.where(y_train == 1, neg_count/pos_count, 1.0)
    
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation='relu',
        solver='adam',
        alpha=alpha,
        learning_rate_init=0.001,
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )
    
    model.fit(X_train_scaled, y_train, sample_weight=sample_weights)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except:
        auc = 0.5
    
    return auc

def compare_algorithms_with_ratios():
    """Compare algorithms with and without ratio features"""
    print("=== ALGORITHM COMPARISON WITH RATIO FEATURES ===")
    print("Comparing baseline vs ratio-enhanced features for each algorithm\\n")
    
    # Load data
    X, y, studies, feature_names = load_data_with_study_info()
    
    if len(X) == 0:
        print("Error: No data loaded.")
        return
    
    # Create ratio-enhanced features
    X_ratios, feature_names_ratios = create_ratio_features(X, feature_names)
    
    # Algorithms to test
    algorithms = {
        'Logistic_Regression': test_logistic_regression,
        'Random_Forest': test_random_forest,
        'Neural_Network': test_neural_network
    }
    
    # Store results for both baseline and ratio versions
    results_baseline = {alg: [] for alg in algorithms.keys()}
    results_ratios = {alg: [] for alg in algorithms.keys()}
    study_results = defaultdict(dict)
    
    # LOSO cross-validation
    unique_studies = sorted(list(set(studies)))
    print(f"Testing on {len(unique_studies)} studies via LOSO cross-validation\\n")
    
    print("Study Performance Comparison (Baseline vs Ratios):")
    print("Study                 LogReg        RanFor        Neural        Samples")
    print("                      Base Ratio   Base Ratio   Base Ratio")  
    print("-" * 75)
    
    for test_study in unique_studies:
        # Split data
        test_mask = studies == test_study
        train_mask = ~test_mask
        
        X_train, X_test = X[train_mask], X[test_mask]
        X_train_r, X_test_r = X_ratios[train_mask], X_ratios[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        # Skip if no variance in test set
        if len(np.unique(y_test)) < 2:
            print(f"{test_study:18s} SKIPPED - no variance in labels")
            continue
        
        study_aucs_baseline = []
        study_aucs_ratios = []
        
        # Test each algorithm with baseline and ratio features
        for alg_name, alg_func in algorithms.items():
            try:
                # Baseline features
                auc_base = alg_func(X_train, X_test, y_train, y_test, use_ratios=False)
                results_baseline[alg_name].append(auc_base)
                study_results[test_study][f"{alg_name}_baseline"] = auc_base
                
                # Ratio-enhanced features
                auc_ratio = alg_func(X_train_r, X_test_r, y_train, y_test, use_ratios=True)
                results_ratios[alg_name].append(auc_ratio)
                study_results[test_study][f"{alg_name}_ratios"] = auc_ratio
                
            except Exception as e:
                print(f"Error with {alg_name} on {test_study}: {e}")
                results_baseline[alg_name].append(0.5)
                results_ratios[alg_name].append(0.5)
                study_results[test_study][f"{alg_name}_baseline"] = 0.5
                study_results[test_study][f"{alg_name}_ratios"] = 0.5
        
        # Display results for this study
        lr_base = study_results[test_study].get('Logistic_Regression_baseline', 0.5)
        lr_ratio = study_results[test_study].get('Logistic_Regression_ratios', 0.5)
        rf_base = study_results[test_study].get('Random_Forest_baseline', 0.5)
        rf_ratio = study_results[test_study].get('Random_Forest_ratios', 0.5)
        nn_base = study_results[test_study].get('Neural_Network_baseline', 0.5)
        nn_ratio = study_results[test_study].get('Neural_Network_ratios', 0.5)
        n_samples = len(y_test)
        
        print(f"{test_study:18s} {lr_base:.3f} {lr_ratio:.3f}   {rf_base:.3f} {rf_ratio:.3f}   {nn_base:.3f} {nn_ratio:.3f}   {n_samples:3d}")
    
    # Calculate overall statistics
    print("\\n" + "=" * 80)
    print("OVERALL RESULTS: BASELINE vs RATIO FEATURES")
    print("=" * 80)
    print("Algorithm              Baseline AUC  Ratio AUC   Improvement   % Change")
    print("-" * 70)
    
    improvements = {}
    for alg_name in algorithms.keys():
        base_mean = np.mean(results_baseline[alg_name])
        ratio_mean = np.mean(results_ratios[alg_name])
        improvement = ratio_mean - base_mean
        pct_change = improvement / base_mean * 100 if base_mean > 0 else 0
        
        improvements[alg_name] = {
            'baseline': base_mean,
            'ratios': ratio_mean,
            'improvement': improvement,
            'pct_change': pct_change
        }
        
        print(f"{alg_name:20s} {base_mean:11.3f}   {ratio_mean:9.3f}   {improvement:+9.3f}    {pct_change:+6.1f}%")
    
    # Find best overall performer
    best_performance = 0
    best_config = None
    for alg in algorithms.keys():
        if improvements[alg]['ratios'] > best_performance:
            best_performance = improvements[alg]['ratios']
            best_config = f"{alg} + Ratios"
    
    print("\\n=== PERFORMANCE ANALYSIS ===")
    print(f"Best configuration: {best_config}")
    print(f"Best mean LOSO AUC: {best_performance:.3f}")
    
    # Count studies where ratios helped vs hurt
    ratio_wins = 0
    ratio_losses = 0
    total_comparisons = 0
    
    for study in study_results:
        for alg in algorithms.keys():
            base_key = f"{alg}_baseline"
            ratio_key = f"{alg}_ratios"
            if base_key in study_results[study] and ratio_key in study_results[study]:
                if study_results[study][ratio_key] > study_results[study][base_key]:
                    ratio_wins += 1
                elif study_results[study][ratio_key] < study_results[study][base_key]:
                    ratio_losses += 1
                total_comparisons += 1
    
    print(f"\\nRatio feature impact:")
    print(f"  Improved performance: {ratio_wins}/{total_comparisons} comparisons ({ratio_wins/total_comparisons*100:.1f}%)")
    print(f"  Decreased performance: {ratio_losses}/{total_comparisons} comparisons ({ratio_losses/total_comparisons*100:.1f}%)")
    
    return improvements, study_results

def main():
    """Main ratio feature comparison"""
    print("=== ALGORITHM COMPARISON WITH RATIO FEATURES ===")
    print("Testing if ratio features improve cross-study performance\\n")
    
    try:
        improvements, study_results = compare_algorithms_with_ratios()
        
        print("\\n=== CONCLUSIONS ===")
        print("✓ Systematic comparison of baseline vs ratio-enhanced features")
        print("✓ Ratio features based on key biomarker discoveries from weighted analysis")
        print("✓ Results show impact of engineered features on cross-study generalization")
        
        print("\\nRatio feature analysis completed!")
        
    except Exception as e:
        print(f"Error in ratio feature analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()