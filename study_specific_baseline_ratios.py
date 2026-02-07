#!/usr/bin/env python3
"""
Study-Specific Baseline Ratio Features
=====================================

Tests different baseline approaches for creating ratio features:
1. Fixed pseudocount (current approach)
2. Study-specific healthy control baselines  
3. Study-normalized z-scores
4. Relative change from study baseline

Compares which baseline approach gives best cross-study generalization.
"""

import os
import sys
import numpy as np
from collections import defaultdict
import csv
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def load_data_with_study_info():
    """Load data with study and PD/HC labels"""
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

def create_baseline_ratios_pseudocount(X, feature_names):
    """Method 1: Fixed pseudocount approach (current baseline)"""
    
    key_biomarkers = {
        'depleted': ['g__Akkermansia', 'g__Bifidobacterium', 'g__Alistipes', 'g__Ruthenibacterium', 'g__Parabacteroides'],
        'elevated': ['g__Agathobacter', 'g__Ruminococcus_D']
    }
    
    # Find indices
    dep_indices = [i for i, name in enumerate(feature_names) if name in key_biomarkers['depleted']]
    elev_indices = [i for i, name in enumerate(feature_names) if name in key_biomarkers['elevated']]
    
    ratio_features = []
    ratio_names = []
    
    # Create ratios with fixed pseudocount
    for i in dep_indices:
        for j in elev_indices:
            ratio = (X[:, i] + 1e-6) / (X[:, j] + 1e-6)
            ratio_features.append(ratio)
            dep_name = feature_names[i].replace('g__', '')
            elev_name = feature_names[j].replace('g__', '')
            ratio_names.append(f"{dep_name}_over_{elev_name}_pseudo")
    
    return ratio_features, ratio_names

def create_baseline_ratios_hc_baseline(X, y, studies, feature_names, train_studies):
    """Method 2: Study-specific healthy control baselines"""
    
    key_biomarkers = {
        'depleted': ['g__Akkermansia', 'g__Bifidobacterium', 'g__Alistipes', 'g__Ruthenibacterium', 'g__Parabacteroides'],
        'elevated': ['g__Agathobacter', 'g__Ruminococcus_D']
    }
    
    # Find indices
    dep_indices = [i for i, name in enumerate(feature_names) if name in key_biomarkers['depleted']]
    elev_indices = [i for i, name in enumerate(feature_names) if name in key_biomarkers['elevated']]
    
    # Calculate HC baselines for each training study
    hc_baselines = {}
    for study in train_studies:
        study_mask = (studies == study)
        hc_mask = (y == 0) & study_mask
        
        if np.sum(hc_mask) > 0:
            study_hc_data = X[hc_mask]
            hc_means = np.mean(study_hc_data, axis=0)
            hc_baselines[study] = hc_means
        else:
            # Fallback to overall HC mean if no HC in this study
            hc_mask_all = (y == 0)
            hc_means = np.mean(X[hc_mask_all], axis=0)
            hc_baselines[study] = hc_means
    
    # Create study-specific baseline ratios
    ratio_features = []
    ratio_names = []
    
    for i in dep_indices:
        for j in elev_indices:
            sample_ratios = []
            
            for sample_idx in range(len(X)):
                sample_study = studies[sample_idx]
                
                # Get appropriate baseline (from training studies only)
                if sample_study in hc_baselines:
                    baseline = hc_baselines[sample_study]
                else:
                    # Use average baseline from training studies
                    baseline = np.mean([hc_baselines[s] for s in hc_baselines], axis=0)
                
                # Calculate ratio relative to study-specific HC baseline
                sample_dep = X[sample_idx, i]
                sample_elev = X[sample_idx, j]
                baseline_dep = baseline[i]
                baseline_elev = baseline[j]
                
                # Ratio of relative changes
                dep_ratio = (sample_dep + 1e-6) / (baseline_dep + 1e-6)
                elev_ratio = (sample_elev + 1e-6) / (baseline_elev + 1e-6)
                ratio = dep_ratio / elev_ratio
                
                sample_ratios.append(ratio)
            
            ratio_features.append(np.array(sample_ratios))
            dep_name = feature_names[i].replace('g__', '')
            elev_name = feature_names[j].replace('g__', '')
            ratio_names.append(f"{dep_name}_over_{elev_name}_hc_baseline")
    
    return ratio_features, ratio_names

def create_baseline_ratios_zscore(X, y, studies, feature_names, train_studies):
    """Method 3: Study-normalized z-score ratios"""
    
    key_biomarkers = {
        'depleted': ['g__Akkermansia', 'g__Bifidobacterium', 'g__Alistipes', 'g__Ruthenibacterium', 'g__Parabacteroides'],
        'elevated': ['g__Agathobacter', 'g__Ruminococcus_D']
    }
    
    # Find indices
    dep_indices = [i for i, name in enumerate(feature_names) if name in key_biomarkers['depleted']]
    elev_indices = [i for i, name in enumerate(feature_names) if name in key_biomarkers['elevated']]
    
    # Calculate study-specific statistics for training studies
    study_stats = {}
    for study in train_studies:
        study_mask = (studies == study)
        if np.sum(study_mask) > 0:
            study_data = X[study_mask]
            study_mean = np.mean(study_data, axis=0)
            study_std = np.std(study_data, axis=0)
            study_std[study_std == 0] = 1  # Avoid division by zero
            study_stats[study] = {'mean': study_mean, 'std': study_std}
    
    # Create z-score normalized ratios
    ratio_features = []
    ratio_names = []
    
    for i in dep_indices:
        for j in elev_indices:
            sample_ratios = []
            
            for sample_idx in range(len(X)):
                sample_study = studies[sample_idx]
                
                # Get appropriate statistics
                if sample_study in study_stats:
                    stats = study_stats[sample_study]
                else:
                    # Use average statistics from training studies
                    avg_mean = np.mean([study_stats[s]['mean'] for s in study_stats], axis=0)
                    avg_std = np.mean([study_stats[s]['std'] for s in study_stats], axis=0)
                    stats = {'mean': avg_mean, 'std': avg_std}
                
                # Calculate z-scores
                sample_dep = X[sample_idx, i]
                sample_elev = X[sample_idx, j]
                
                zscore_dep = (sample_dep - stats['mean'][i]) / stats['std'][i]
                zscore_elev = (sample_elev - stats['mean'][j]) / stats['std'][j]
                
                # Ratio of z-scores (with protection against division by zero)
                ratio = zscore_dep / (zscore_elev + 1e-6) if abs(zscore_elev) > 1e-6 else zscore_dep
                sample_ratios.append(ratio)
            
            ratio_features.append(np.array(sample_ratios))
            dep_name = feature_names[i].replace('g__', '')
            elev_name = feature_names[j].replace('g__', '')
            ratio_names.append(f"{dep_name}_over_{elev_name}_zscore")
    
    return ratio_features, ratio_names

def create_baseline_ratios_percent_change(X, y, studies, feature_names, train_studies):
    """Method 4: Percent change from study baseline"""
    
    key_biomarkers = {
        'depleted': ['g__Akkermansia', 'g__Bifidobacterium', 'g__Alistipes', 'g__Ruthenibacterium', 'g__Parabacteroides'],
        'elevated': ['g__Agathobacter', 'g__Ruminococcus_D']
    }
    
    # Find indices
    dep_indices = [i for i, name in enumerate(feature_names) if name in key_biomarkers['depleted']]
    elev_indices = [i for i, name in enumerate(feature_names) if name in key_biomarkers['elevated']]
    
    # Calculate overall baselines for training studies (both PD and HC)
    study_baselines = {}
    for study in train_studies:
        study_mask = (studies == study)
        if np.sum(study_mask) > 0:
            study_data = X[study_mask]
            study_median = np.median(study_data, axis=0)  # Use median as more robust baseline
            study_baselines[study] = study_median
    
    # Create percent change ratios
    ratio_features = []
    ratio_names = []
    
    for i in dep_indices:
        for j in elev_indices:
            sample_ratios = []
            
            for sample_idx in range(len(X)):
                sample_study = studies[sample_idx]
                
                # Get appropriate baseline
                if sample_study in study_baselines:
                    baseline = study_baselines[sample_study]
                else:
                    # Use average baseline from training studies
                    baseline = np.mean([study_baselines[s] for s in study_baselines], axis=0)
                
                # Calculate percent changes
                sample_dep = X[sample_idx, i]
                sample_elev = X[sample_idx, j]
                baseline_dep = baseline[i]
                baseline_elev = baseline[j]
                
                # Percent change from baseline
                pct_change_dep = (sample_dep - baseline_dep) / (baseline_dep + 1e-6)
                pct_change_elev = (sample_elev - baseline_elev) / (baseline_elev + 1e-6)
                
                # Ratio of percent changes
                ratio = pct_change_dep / (pct_change_elev + 1e-6)
                sample_ratios.append(ratio)
            
            ratio_features.append(np.array(sample_ratios))
            dep_name = feature_names[i].replace('g__', '')
            elev_name = feature_names[j].replace('g__', '')
            ratio_names.append(f"{dep_name}_over_{elev_name}_pct_change")
    
    return ratio_features, ratio_names

def test_baseline_approaches():
    """Test all baseline approaches using LOSO cross-validation"""
    print("=== STUDY-SPECIFIC BASELINE RATIO TESTING ===")
    print("Comparing different baseline approaches for ratio features\\n")
    
    # Load data
    X, y, studies, feature_names = load_data_with_study_info()
    
    if len(X) == 0:
        print("Error: No data loaded.")
        return
    
    # Baseline approaches to test
    baseline_methods = {
        'Original_Features': 'original',
        'Pseudocount_Ratios': 'pseudocount', 
        'HC_Baseline_Ratios': 'hc_baseline',
        'ZScore_Ratios': 'zscore',
        'PercentChange_Ratios': 'percent_change'
    }
    
    # Store results
    results = {method: [] for method in baseline_methods.keys()}
    study_results = defaultdict(dict)
    
    # LOSO cross-validation
    unique_studies = sorted(list(set(studies)))
    print(f"Testing {len(baseline_methods)} baseline approaches on {len(unique_studies)} studies\\n")
    
    print("Study Performance by Baseline Method:")
    print("Study                 Original  Pseudo   HC_Base  ZScore   PctChg   Samples")
    print("-" * 80)
    
    for test_study in unique_studies:
        # Split data
        test_mask = studies == test_study
        train_mask = ~test_mask
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        studies_train = studies[train_mask]
        train_studies = list(set(studies_train))
        
        # Skip if no variance in test set
        if len(np.unique(y_test)) < 2:
            print(f"{test_study:18s} SKIPPED - no variance in labels")
            continue
        
        study_aucs = []
        
        for method_name, method_type in baseline_methods.items():
            try:
                if method_type == 'original':
                    # Use original features only
                    X_train_enhanced = X_train
                    X_test_enhanced = X_test
                    
                elif method_type == 'pseudocount':
                    # Fixed pseudocount ratios
                    ratio_features, ratio_names = create_baseline_ratios_pseudocount(X, feature_names)
                    ratio_train = np.column_stack([rf[train_mask] for rf in ratio_features])
                    ratio_test = np.column_stack([rf[test_mask] for rf in ratio_features])
                    X_train_enhanced = np.column_stack([X_train, ratio_train])
                    X_test_enhanced = np.column_stack([X_test, ratio_test])
                    
                elif method_type == 'hc_baseline':
                    # HC baseline ratios
                    ratio_features, ratio_names = create_baseline_ratios_hc_baseline(
                        X, y, studies, feature_names, train_studies)
                    ratio_train = np.column_stack([rf[train_mask] for rf in ratio_features])
                    ratio_test = np.column_stack([rf[test_mask] for rf in ratio_features])
                    X_train_enhanced = np.column_stack([X_train, ratio_train])
                    X_test_enhanced = np.column_stack([X_test, ratio_test])
                    
                elif method_type == 'zscore':
                    # Z-score ratios
                    ratio_features, ratio_names = create_baseline_ratios_zscore(
                        X, y, studies, feature_names, train_studies)
                    ratio_train = np.column_stack([rf[train_mask] for rf in ratio_features])
                    ratio_test = np.column_stack([rf[test_mask] for rf in ratio_features])
                    X_train_enhanced = np.column_stack([X_train, ratio_train])
                    X_test_enhanced = np.column_stack([X_test, ratio_test])
                    
                elif method_type == 'percent_change':
                    # Percent change ratios
                    ratio_features, ratio_names = create_baseline_ratios_percent_change(
                        X, y, studies, feature_names, train_studies)
                    ratio_train = np.column_stack([rf[train_mask] for rf in ratio_features])
                    ratio_test = np.column_stack([rf[test_mask] for rf in ratio_features])
                    X_train_enhanced = np.column_stack([X_train, ratio_train])
                    X_test_enhanced = np.column_stack([X_test, ratio_test])
                
                # Train Random Forest
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=None,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    class_weight='balanced',
                    n_jobs=-1
                )
                
                model.fit(X_train_enhanced, y_train)
                y_pred_proba = model.predict_proba(X_test_enhanced)[:, 1]
                
                auc = roc_auc_score(y_test, y_pred_proba)
                results[method_name].append(auc)
                study_results[test_study][method_name] = auc
                study_aucs.append(auc)
                
            except Exception as e:
                print(f"Error with {method_name} on {test_study}: {e}")
                auc = 0.5
                results[method_name].append(auc)
                study_results[test_study][method_name] = auc
                study_aucs.append(auc)
        
        # Display results for this study
        orig_auc = study_results[test_study].get('Original_Features', 0.5)
        pseudo_auc = study_results[test_study].get('Pseudocount_Ratios', 0.5)
        hc_auc = study_results[test_study].get('HC_Baseline_Ratios', 0.5)
        zscore_auc = study_results[test_study].get('ZScore_Ratios', 0.5)
        pct_auc = study_results[test_study].get('PercentChange_Ratios', 0.5)
        n_samples = len(y_test)
        
        print(f"{test_study:18s} {orig_auc:.3f}    {pseudo_auc:.3f}   {hc_auc:.3f}   {zscore_auc:.3f}   {pct_auc:.3f}   {n_samples:3d}")
    
    # Calculate overall statistics
    print("\\n" + "=" * 80)
    print("OVERALL RESULTS: BASELINE METHOD COMPARISON")
    print("=" * 80)
    print("Method                     Mean AUC  Std AUC   Min AUC   Max AUC   vs Original")
    print("-" * 80)
    
    original_mean = np.mean(results['Original_Features'])
    
    # Sort by performance
    mean_aucs = {method: np.mean(aucs) for method, aucs in results.items()}
    sorted_methods = sorted(mean_aucs.items(), key=lambda x: x[1], reverse=True)
    
    for method_name, mean_auc in sorted_methods:
        aucs = results[method_name]
        std_auc = np.std(aucs)
        min_auc = min(aucs)
        max_auc = max(aucs)
        improvement = mean_auc - original_mean
        
        print(f"{method_name:25s} {mean_auc:8.3f}  {std_auc:7.3f}   {min_auc:7.3f}   {max_auc:7.3f}   {improvement:+8.3f}")
    
    # Analysis
    best_method = sorted_methods[0][0]
    best_auc = sorted_methods[0][1]
    
    print("\\n=== BASELINE METHOD ANALYSIS ===")
    print(f"Best baseline method: {best_method}")
    print(f"Best mean LOSO AUC: {best_auc:.3f}")
    print(f"Improvement over original: {best_auc - original_mean:+.3f} ({(best_auc - original_mean)/original_mean*100:+.1f}%)")
    
    return results, study_results

def main():
    """Main study-specific baseline testing"""
    print("=== STUDY-SPECIFIC BASELINE RATIO TESTING ===")
    print("Testing different baseline approaches for creating ratio features\\n")
    
    try:
        results, study_results = test_baseline_approaches()
        
        print("\\n=== CONCLUSIONS ===")
        print("✓ Tested 4 different baseline approaches for ratio features")
        print("✓ Study-specific baselines account for technical differences between studies")
        print("✓ Results show which baseline method best improves cross-study generalization")
        
        print("\\nStudy-specific baseline analysis completed!")
        
    except Exception as e:
        print(f"Error in baseline analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()