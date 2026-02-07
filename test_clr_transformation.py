#!/usr/bin/env python3
"""
CLR Transformation Test
======================

Apply Centered Log-Ratio (CLR) transformation for proper compositional data analysis
and compare against the 60.9% Random Forest baseline.
"""

import os
import sys
import numpy as np
from collections import defaultdict
import csv
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier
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
    # Using 1e-6 which is appropriate given our data range (0.000001-0.008342)
    X_pseudo = X + 1e-6
    
    # Calculate geometric mean for each sample
    geom_means = gmean(X_pseudo, axis=1)
    
    # Apply CLR transformation: log(x_i / geometric_mean(x))
    X_clr = np.log(X_pseudo / geom_means.reshape(-1, 1))
    
    print(f"CLR transform completed. Shape: {X_clr.shape}")
    print(f"CLR value range: {np.min(X_clr):.3f} to {np.max(X_clr):.3f}")
    return X_clr

def test_clr_transformation():
    """Test CLR transformation vs baseline Random Forest"""
    print("=== CLR TRANSFORMATION TEST ===")
    print("Testing proper compositional data analysis vs raw relative abundances\n")
    
    # Load data
    X, y, studies, feature_names = load_data_with_study_info()
    
    if len(X) == 0:
        print("Error: No data loaded.")
        return
    
    # Test approaches
    approaches = {
        'Baseline_RF': 'baseline',
        'CLR_RF': 'clr_rf',
        'CLR_LogReg': 'clr_lr'
    }
    
    # Store results
    results = {approach: [] for approach in approaches.keys()}
    study_results = defaultdict(dict)
    
    # LOSO cross-validation
    unique_studies = sorted(list(set(studies)))
    print(f"Testing {len(approaches)} approaches on {len(unique_studies)} studies\n")
    
    print("Study Performance by Approach:")
    print("Study                 BaseRF   CLR_RF   CLR_LR   Samples")
    print("-" * 60)
    
    for test_study in unique_studies:
        # Split data
        test_mask = studies == test_study
        train_mask = ~test_mask
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        # Skip if no variance
        if len(np.unique(y_test)) < 2:
            print(f"{test_study:18s} SKIPPED - no variance in labels")
            continue
        
        # Apply CLR transformation
        X_train_clr = clr_transform(X_train)
        X_test_clr = clr_transform(X_test)
        
        for approach_name, approach_type in approaches.items():
            try:
                if approach_type == 'baseline':
                    # Standard Random Forest on raw relative abundances
                    model = RandomForestClassifier(
                        n_estimators=100, max_depth=None, min_samples_split=2,
                        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
                    )
                    model.fit(X_train, y_train)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                elif approach_type == 'clr_rf':
                    # Random Forest on CLR-transformed data
                    model = RandomForestClassifier(
                        n_estimators=100, max_depth=None, min_samples_split=2,
                        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
                    )
                    model.fit(X_train_clr, y_train)
                    y_pred_proba = model.predict_proba(X_test_clr)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                elif approach_type == 'clr_lr':
                    # Logistic Regression on CLR-transformed data
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train_clr)
                    X_test_scaled = scaler.transform(X_test_clr)
                    
                    model = LogisticRegression(
                        penalty='l2', C=1.0, random_state=42, max_iter=2000, 
                        class_weight='balanced'
                    )
                    model.fit(X_train_scaled, y_train)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                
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
        clr_lr = study_results[test_study].get('CLR_LogReg', 0.5)
        n_samples = len(y_test)
        
        print(f"{test_study:18s} {base_rf:.3f}    {clr_rf:.3f}    {clr_lr:.3f}    {n_samples:3d}")
    
    # Calculate overall statistics
    print("\n" + "=" * 70)
    print("OVERALL RESULTS: CLR TRANSFORMATION ANALYSIS")
    print("=" * 70)
    print("Approach               Mean AUC  Std AUC   Min AUC   Max AUC   vs Baseline")
    print("-" * 70)
    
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
    
    print("\n=== CLR TRANSFORMATION ANALYSIS ===")
    print(f"Best approach: {best_approach}")
    print(f"Best mean LOSO AUC: {best_auc:.3f}")
    print(f"Improvement over baseline: {best_auc - baseline_mean:+.3f} ({(best_auc - baseline_mean)/baseline_mean*100:+.1f}%)")
    
    # CLR-specific analysis
    clr_rf_improvement = np.mean(results['CLR_RF']) - baseline_mean
    clr_lr_improvement = np.mean(results['CLR_LogReg']) - baseline_mean
    
    print(f"\n=== CLR IMPACT ANALYSIS ===")
    print(f"CLR + Random Forest improvement: {clr_rf_improvement:+.3f} ({clr_rf_improvement/baseline_mean*100:+.1f}%)")
    print(f"CLR + Logistic Regression improvement: {clr_lr_improvement:+.3f} ({clr_lr_improvement/baseline_mean*100:+.1f}%)")
    
    if clr_rf_improvement > 0.001 or clr_lr_improvement > 0.001:
        print("✓ CLR transformation shows meaningful improvement for compositional microbiome data")
    else:
        print("- CLR transformation shows minimal impact (may indicate data preprocessing artifacts)")
    
    # Study-specific insights
    clr_wins = 0
    clr_losses = 0
    for study in study_results:
        if 'Baseline_RF' in study_results[study] and 'CLR_RF' in study_results[study]:
            if study_results[study]['CLR_RF'] > study_results[study]['Baseline_RF']:
                clr_wins += 1
            else:
                clr_losses += 1
    
    print(f"\nCLR wins vs baseline: {clr_wins}/{clr_wins + clr_losses} studies ({clr_wins/(clr_wins + clr_losses)*100:.1f}%)")
    
    return results, study_results

def main():
    """Main CLR transformation testing"""
    print("=== CLR TRANSFORMATION TEST ===")
    print("Testing proper compositional data analysis on microbiome relative abundances\n")
    
    try:
        results, study_results = test_clr_transformation()
        
        print("\n=== CONCLUSIONS ===")
        print("✓ Applied proper CLR transformation for compositional microbiome data")
        print("✓ Compared against 60.9% Random Forest baseline on raw relative abundances")
        print("✓ Assessed impact of compositional data methods on cross-study generalization")
        
        print("\nCLR transformation analysis completed!")
        
    except Exception as e:
        print(f"Error in analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()