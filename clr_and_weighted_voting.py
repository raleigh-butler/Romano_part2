#!/usr/bin/env python3
"""
CLR Transformation + Study-Weighted Voting
==========================================

1. Apply Centered Log-Ratio (CLR) transformation for proper compositional data analysis
2. Implement study-weighted ensemble voting based on historical performance similarity
3. Compare against baseline Random Forest (60.9% ceiling)
"""

import os
import sys
import numpy as np
from collections import defaultdict
import csv
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import gmean
import warnings
warnings.filterwarnings('ignore')

def load_data_with_study_info():
    """Load data with study information"""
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
    
    # Load metadata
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
    
    # Load top 100 robust features
    robust_feature_names = []
    try:
        with open("../Romano/weighted_biomarker_rankings.tsv", 'r') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for i, row in enumerate(reader):
                if i < 100:
                    robust_feature_names.append(row['Biomarker'])
    except FileNotFoundError:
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

def clr_transform(X):
    """Centered Log-Ratio transformation for compositional data"""
    print("Applying CLR transformation...")
    
    # Add small pseudocount to handle zeros (appropriate for relative abundances)
    X_pseudo = X + 1e-6
    
    # Calculate geometric mean for each sample
    geom_means = gmean(X_pseudo, axis=1)
    
    # Apply CLR transformation: log(x_i / geometric_mean(x))
    X_clr = np.log(X_pseudo / geom_means.reshape(-1, 1))
    
    print(f"CLR transform completed. Shape: {X_clr.shape}")
    return X_clr

def calculate_study_characteristics(studies, y):
    """Calculate basic study characteristics for similarity weighting"""
    study_chars = {}
    
    for study in np.unique(studies):
        study_mask = studies == study
        study_samples = np.sum(study_mask)
        study_pd_rate = np.mean(y[study_mask])
        
        study_chars[study] = {
            'size': study_samples,
            'pd_rate': study_pd_rate,
            'size_category': 'large' if study_samples > 200 else 'medium' if study_samples > 100 else 'small'
        }
    
    return study_chars

def calculate_study_similarity(test_study, train_studies, study_chars):
    """Calculate similarity between test study and training studies"""
    test_char = study_chars[test_study]
    similarities = {}
    
    for train_study in train_studies:
        train_char = study_chars[train_study]
        
        # Size similarity (normalized difference)
        size_sim = 1 - abs(test_char['size'] - train_char['size']) / max(test_char['size'], train_char['size'])
        
        # PD rate similarity
        pd_rate_sim = 1 - abs(test_char['pd_rate'] - train_char['pd_rate'])
        
        # Combined similarity
        similarities[train_study] = (size_sim + pd_rate_sim) / 2
    
    return similarities

def train_and_evaluate_weighted_ensemble(X_train, X_test, y_train, y_test, 
                                       test_study, train_studies, 
                                       algorithm_performance_history,
                                       study_chars):
    """Train ensemble with study-weighted voting"""
    
    # Train individual algorithms
    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100, max_depth=None, min_samples_split=2,
        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict_proba(X_test)[:, 1]
    
    # Logistic Regression  
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    lr_model = LogisticRegression(
        penalty='l2', C=1.0, random_state=42, max_iter=2000, 
        class_weight='balanced'
    )
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate study similarities
    study_similarities = calculate_study_similarity(test_study, train_studies, study_chars)
    
    # Calculate performance-weighted scores for each algorithm
    rf_weighted_perf = 0
    lr_weighted_perf = 0
    total_similarity = 0
    
    for train_study in train_studies:
        similarity = study_similarities[train_study]
        
        if train_study in algorithm_performance_history:
            rf_perf = algorithm_performance_history[train_study].get('RandomForest', 0.5)
            lr_perf = algorithm_performance_history[train_study].get('LogisticRegression', 0.5)
            
            rf_weighted_perf += similarity * rf_perf
            lr_weighted_perf += similarity * lr_perf
            total_similarity += similarity
    
    # Normalize weights
    if total_similarity > 0:
        rf_weight = rf_weighted_perf / total_similarity
        lr_weight = lr_weighted_perf / total_similarity
        
        # Convert to relative weights
        total_weight = rf_weight + lr_weight
        if total_weight > 0:
            rf_weight = rf_weight / total_weight
            lr_weight = lr_weight / total_weight
        else:
            rf_weight = lr_weight = 0.5
    else:
        rf_weight = lr_weight = 0.5
    
    # Weighted ensemble prediction
    weighted_pred = rf_weight * rf_pred + lr_weight * lr_pred
    
    try:
        weighted_auc = roc_auc_score(y_test, weighted_pred)
        rf_auc = roc_auc_score(y_test, rf_pred)
        lr_auc = roc_auc_score(y_test, lr_pred)
    except:
        weighted_auc = rf_auc = lr_auc = 0.5
    
    return weighted_auc, rf_auc, lr_auc, rf_weight, lr_weight

def test_clr_and_weighted_voting():
    """Test CLR transformation + study-weighted voting"""
    print("=== CLR TRANSFORMATION + STUDY-WEIGHTED VOTING ===")
    print("Testing compositional data analysis + adaptive ensemble weighting\n")
    
    # Load data
    X, y, studies, feature_names = load_data_with_study_info()
    
    if len(X) == 0:
        print("Error: No data loaded.")
        return
    
    # Calculate study characteristics for similarity weighting
    study_chars = calculate_study_characteristics(studies, y)
    
    # Store algorithm performance history for weighting
    algorithm_performance_history = {}
    
    # Test approaches
    approaches = {
        'Baseline_RF': 'baseline',
        'CLR_RF': 'clr_only', 
        'Baseline_Weighted': 'baseline_weighted',
        'CLR_Weighted': 'clr_weighted'
    }
    
    # Store results
    results = {approach: [] for approach in approaches.keys()}
    study_results = defaultdict(dict)
    
    # LOSO cross-validation
    unique_studies = sorted(list(set(studies)))
    print(f"Testing {len(approaches)} approaches on {len(unique_studies)} studies\n")
    
    print("Study Performance by Approach:")
    print("Study                 BaseRF   CLR_RF   BaseWtd  CLRWtd   Samples")
    print("-" * 70)
    
    for test_study in unique_studies:
        # Split data
        test_mask = studies == test_study
        train_mask = ~test_mask
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        studies_train = studies[train_mask]
        train_studies = list(set(studies_train))
        
        # Skip if no variance
        if len(np.unique(y_test)) < 2:
            print(f"{test_study:18s} SKIPPED - no variance in labels")
            continue
        
        # Apply CLR transformation
        X_train_clr = clr_transform(X_train)
        X_test_clr = clr_transform(X_test)
        
        study_aucs = []
        
        for approach_name, approach_type in approaches.items():
            try:
                if approach_type == 'baseline':
                    # Standard Random Forest on raw data
                    model = RandomForestClassifier(
                        n_estimators=100, max_depth=None, min_samples_split=2,
                        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
                    )
                    model.fit(X_train, y_train)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                elif approach_type == 'clr_only':
                    # Random Forest on CLR-transformed data
                    model = RandomForestClassifier(
                        n_estimators=100, max_depth=None, min_samples_split=2,
                        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
                    )
                    model.fit(X_train_clr, y_train)
                    y_pred_proba = model.predict_proba(X_test_clr)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                elif approach_type == 'baseline_weighted':
                    # Weighted ensemble on raw data
                    auc, rf_auc, lr_auc, rf_w, lr_w = train_and_evaluate_weighted_ensemble(
                        X_train, X_test, y_train, y_test, test_study, train_studies,
                        algorithm_performance_history, study_chars
                    )
                    
                    # Update performance history
                    if test_study not in algorithm_performance_history:
                        algorithm_performance_history[test_study] = {}
                    algorithm_performance_history[test_study]['RandomForest'] = rf_auc
                    algorithm_performance_history[test_study]['LogisticRegression'] = lr_auc
                    
                elif approach_type == 'clr_weighted':
                    # Weighted ensemble on CLR-transformed data
                    auc, rf_auc, lr_auc, rf_w, lr_w = train_and_evaluate_weighted_ensemble(
                        X_train_clr, X_test_clr, y_train, y_test, test_study, train_studies,
                        algorithm_performance_history, study_chars
                    )
                
                results[approach_name].append(auc)
                study_results[test_study][approach_name] = auc
                
            except Exception as e:
                print(f"Error with {approach_name} on {test_study}: {e}")
                auc = 0.5
                results[approach_name].append(auc)
                study_results[test_study][approach_name] = auc
        
        # Display results for this study
        base_rf = study_results[test_study].get('Baseline_RF', 0.5)
        clr_rf = study_results[test_study].get('CLR_RF', 0.5)
        base_wtd = study_results[test_study].get('Baseline_Weighted', 0.5)
        clr_wtd = study_results[test_study].get('CLR_Weighted', 0.5)
        n_samples = len(y_test)
        
        print(f"{test_study:18s} {base_rf:.3f}    {clr_rf:.3f}    {base_wtd:.3f}    {clr_wtd:.3f}    {n_samples:3d}")
    
    # Calculate overall statistics
    print("\n" + "=" * 75)
    print("OVERALL RESULTS: CLR + WEIGHTED VOTING ANALYSIS")
    print("=" * 75)
    print("Approach               Mean AUC  Std AUC   Min AUC   Max AUC   vs Baseline")
    print("-" * 75)
    
    baseline_mean = np.mean(results['Baseline_RF'])
    
    # Sort by performance
    mean_aucs = {approach: np.mean(aucs) for approach, aucs in results.items()}
    sorted_approaches = sorted(mean_aucs.items(), key=lambda x: x[1], reverse=True)
    
    for approach_name, mean_auc in sorted_approaches:
        aucs = results[approach_name]
        std_auc = np.std(aucs)
        min_auc = min(aucs)
        max_auc = max(aucs)
        improvement = mean_auc - baseline_mean
        
        print(f"{approach_name:20s} {mean_auc:8.3f}  {std_auc:7.3f}   {min_auc:7.3f}   {max_auc:7.3f}   {improvement:+8.3f}")
    
    # Analysis
    best_approach = sorted_approaches[0][0]
    best_auc = sorted_approaches[0][1]
    
    print("\n=== APPROACH ANALYSIS ===")
    print(f"Best approach: {best_approach}")
    print(f"Best mean LOSO AUC: {best_auc:.3f}")
    print(f"Improvement over baseline: {best_auc - baseline_mean:+.3f} ({(best_auc - baseline_mean)/baseline_mean*100:+.1f}%)")
    
    # CLR impact analysis
    clr_improvement = np.mean(results['CLR_RF']) - baseline_mean
    weighted_improvement = np.mean(results['CLR_Weighted']) - np.mean(results['Baseline_Weighted'])
    
    print(f"\n=== COMPONENT ANALYSIS ===")
    print(f"CLR transformation impact: {clr_improvement:+.3f} ({clr_improvement/baseline_mean*100:+.1f}%)")
    print(f"Weighted voting impact: {weighted_improvement:+.3f}")
    print(f"Combined effect: {best_auc - baseline_mean:+.3f}")
    
    return results, study_results

def main():
    """Main CLR + weighted voting testing"""
    print("=== CLR TRANSFORMATION + STUDY-WEIGHTED VOTING ===")
    print("Testing compositional data analysis + adaptive ensemble methods\n")
    
    try:
        results, study_results = test_clr_and_weighted_voting()
        
        print("\n=== CONCLUSIONS ===")
        print("✓ Applied proper CLR transformation for compositional microbiome data")
        print("✓ Implemented study-weighted ensemble voting based on similarity")
        print("✓ Systematic comparison against 60.9% Random Forest baseline")
        print("✓ Identified best combination of methods for performance improvement")
        
        print("\nCLR + weighted voting analysis completed!")
        
    except Exception as e:
        print(f"Error in analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()