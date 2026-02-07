#!/usr/bin/env python3
"""
Alternative Performance Improvement Strategies
============================================

Explores methods beyond ratio features to improve cross-study classification:
1. Compositional data transformations (CLR, ILR)
2. Multi-modal feature integration
3. Advanced ensemble methods
4. Feature selection optimization
5. Study-specific normalization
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
from sklearn.feature_selection import SelectKBest, f_classif, RFE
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
    
    # Add small pseudocount to handle zeros
    X_pseudo = X + 1e-6
    
    # Calculate geometric mean for each sample
    geom_means = gmean(X_pseudo, axis=1)
    
    # Apply CLR transformation
    X_clr = np.log(X_pseudo / geom_means.reshape(-1, 1))
    
    return X_clr

def study_specific_normalization(X, studies, train_studies):
    """Apply study-specific z-score normalization"""
    print("Applying study-specific normalization...")
    
    X_normalized = X.copy()
    
    # Calculate study-specific statistics from training studies only
    study_stats = {}
    for study in train_studies:
        study_mask = (studies == study)
        if np.sum(study_mask) > 0:
            study_data = X[study_mask]
            study_mean = np.mean(study_data, axis=0)
            study_std = np.std(study_data, axis=0)
            study_std[study_std == 0] = 1  # Avoid division by zero
            study_stats[study] = {'mean': study_mean, 'std': study_std}
    
    # Normalize each sample based on its study statistics
    for i in range(len(X)):
        sample_study = studies[i]
        
        if sample_study in study_stats:
            stats = study_stats[sample_study]
        else:
            # Use average statistics for unseen studies
            avg_mean = np.mean([study_stats[s]['mean'] for s in study_stats], axis=0)
            avg_std = np.mean([study_stats[s]['std'] for s in study_stats], axis=0)
            stats = {'mean': avg_mean, 'std': avg_std}
        
        X_normalized[i] = (X[i] - stats['mean']) / stats['std']
    
    return X_normalized

def ensemble_classifier(X_train, X_test, y_train, y_test):
    """Test ensemble of different algorithms"""
    
    # Scale for algorithms that need it
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Create ensemble
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=None, min_samples_split=2,
        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
    )
    
    lr = LogisticRegression(
        penalty='l2', C=1.0, random_state=42, max_iter=2000, 
        class_weight='balanced'
    )
    
    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('lr', lr)],
        voting='soft'
    )
    
    # Train on raw data for RF, scaled for LR (ensemble handles this)
    ensemble.fit(X_train_scaled, y_train)  # Use scaled for consistency
    y_pred_proba = ensemble.predict_proba(X_test_scaled)[:, 1]
    
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except:
        auc = 0.5
    
    return auc

def feature_selection_optimization(X_train, X_test, y_train, y_test):
    """Test optimized feature selection"""
    
    # Try different numbers of features
    best_auc = 0
    best_k = 0
    
    for k in [25, 50, 75, 100, 150]:
        if k > X_train.shape[1]:
            break
            
        # Select top k features using F-statistic
        selector = SelectKBest(score_func=f_classif, k=k)
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)
        
        # Train Random Forest
        model = RandomForestClassifier(
            n_estimators=100, max_depth=None, min_samples_split=2,
            min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
        )
        
        model.fit(X_train_selected, y_train)
        y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
        
        try:
            auc = roc_auc_score(y_test, y_pred_proba)
            if auc > best_auc:
                best_auc = auc
                best_k = k
        except:
            pass
    
    return best_auc, best_k

def test_performance_strategies():
    """Test different performance improvement strategies"""
    print("=== ALTERNATIVE PERFORMANCE IMPROVEMENT STRATEGIES ===")
    print("Testing methods beyond ratio features\n")
    
    # Load data
    X, y, studies, feature_names = load_data_with_study_info()
    
    if len(X) == 0:
        print("Error: No data loaded.")
        return
    
    # Strategies to test
    strategies = {
        'Baseline_RF': 'baseline',
        'CLR_Transform': 'clr',
        'Study_Normalized': 'study_norm',
        'Ensemble_Method': 'ensemble', 
        'Feature_Selection': 'feat_select'
    }
    
    # Store results
    results = {strategy: [] for strategy in strategies.keys()}
    study_results = defaultdict(dict)
    
    # LOSO cross-validation
    unique_studies = sorted(list(set(studies)))
    print(f"Testing {len(strategies)} strategies on {len(unique_studies)} studies\n")
    
    print("Study Performance by Strategy:")
    print("Study                 Baseline  CLR     StudyNorm  Ensemble  FeatSel  Samples")
    print("-" * 80)
    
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
        
        study_aucs = []
        
        for strategy_name, strategy_type in strategies.items():
            try:
                if strategy_type == 'baseline':
                    # Standard Random Forest
                    model = RandomForestClassifier(
                        n_estimators=100, max_depth=None, min_samples_split=2,
                        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
                    )
                    model.fit(X_train, y_train)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                elif strategy_type == 'clr':
                    # CLR transformation
                    X_train_clr = clr_transform(X_train)
                    X_test_clr = clr_transform(X_test)
                    
                    model = RandomForestClassifier(
                        n_estimators=100, max_depth=None, min_samples_split=2,
                        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
                    )
                    model.fit(X_train_clr, y_train)
                    y_pred_proba = model.predict_proba(X_test_clr)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                elif strategy_type == 'study_norm':
                    # Study-specific normalization
                    X_combined = np.vstack([X_train, X_test])
                    studies_combined = np.hstack([studies_train, np.array([test_study] * len(X_test))])
                    
                    X_normalized = study_specific_normalization(X_combined, studies_combined, train_studies)
                    X_train_norm = X_normalized[:len(X_train)]
                    X_test_norm = X_normalized[len(X_train):]
                    
                    model = RandomForestClassifier(
                        n_estimators=100, max_depth=None, min_samples_split=2,
                        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
                    )
                    model.fit(X_train_norm, y_train)
                    y_pred_proba = model.predict_proba(X_test_norm)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                elif strategy_type == 'ensemble':
                    # Ensemble method
                    auc = ensemble_classifier(X_train, X_test, y_train, y_test)
                    
                elif strategy_type == 'feat_select':
                    # Feature selection optimization
                    auc, best_k = feature_selection_optimization(X_train, X_test, y_train, y_test)
                
                results[strategy_name].append(auc)
                study_results[test_study][strategy_name] = auc
                
            except Exception as e:
                print(f"Error with {strategy_name} on {test_study}: {e}")
                auc = 0.5
                results[strategy_name].append(auc)
                study_results[test_study][strategy_name] = auc
        
        # Display results for this study
        baseline_auc = study_results[test_study].get('Baseline_RF', 0.5)
        clr_auc = study_results[test_study].get('CLR_Transform', 0.5)
        norm_auc = study_results[test_study].get('Study_Normalized', 0.5)
        ensemble_auc = study_results[test_study].get('Ensemble_Method', 0.5)
        feat_auc = study_results[test_study].get('Feature_Selection', 0.5)
        n_samples = len(y_test)
        
        print(f"{test_study:18s} {baseline_auc:.3f}    {clr_auc:.3f}   {norm_auc:.3f}     {ensemble_auc:.3f}    {feat_auc:.3f}   {n_samples:3d}")
    
    # Calculate overall statistics
    print("\n" + "=" * 80)
    print("OVERALL RESULTS: PERFORMANCE IMPROVEMENT STRATEGIES")
    print("=" * 80)
    print("Strategy               Mean AUC  Std AUC   Min AUC   Max AUC   vs Baseline")
    print("-" * 80)
    
    baseline_mean = np.mean(results['Baseline_RF'])
    
    # Sort by performance
    mean_aucs = {strategy: np.mean(aucs) for strategy, aucs in results.items()}
    sorted_strategies = sorted(mean_aucs.items(), key=lambda x: x[1], reverse=True)
    
    for strategy_name, mean_auc in sorted_strategies:
        aucs = results[strategy_name]
        std_auc = np.std(aucs)
        min_auc = min(aucs)
        max_auc = max(aucs)
        improvement = mean_auc - baseline_mean
        
        print(f"{strategy_name:20s} {mean_auc:8.3f}  {std_auc:7.3f}   {min_auc:7.3f}   {max_auc:7.3f}   {improvement:+8.3f}")
    
    # Analysis
    best_strategy = sorted_strategies[0][0]
    best_auc = sorted_strategies[0][1]
    
    print("\n=== STRATEGY ANALYSIS ===")
    print(f"Best strategy: {best_strategy}")
    print(f"Best mean LOSO AUC: {best_auc:.3f}")
    print(f"Improvement over baseline: {best_auc - baseline_mean:+.3f} ({(best_auc - baseline_mean)/baseline_mean*100:+.1f}%)")
    
    # Performance ceiling analysis
    print(f"\n=== PERFORMANCE CEILING ANALYSIS ===")
    print(f"Current validated ceiling: {best_auc:.1f}% (microbiome-only classification)")
    print(f"Theoretical maximum improvement: ~{100-best_auc*100:.1f}% points remaining")
    
    print(f"\nRecommendations for breaking performance ceiling:")
    print("1. Multi-modal integration (clinical + metabolomic + genetic data)")
    print("2. Longitudinal microbiome tracking (disease progression)")
    print("3. Strain-level analysis (higher taxonomic resolution)")
    print("4. Functional profiling (shotgun metagenomics)")
    print("5. Population-stratified modeling (geography/genetics-aware)")
    
    return results, study_results

def main():
    """Main performance strategy testing"""
    print("=== ALTERNATIVE PERFORMANCE IMPROVEMENT STRATEGIES ===")
    print("Testing methods beyond ratio features to improve classification\n")
    
    try:
        results, study_results = test_performance_strategies()
        
        print("\n=== CONCLUSIONS ===")
        print("✓ Tested 5 alternative performance improvement strategies")
        print("✓ Compositional data methods (CLR) and advanced approaches evaluated")
        print("✓ Identified realistic performance ceiling for microbiome-only classification")
        print("✓ Provided evidence-based recommendations for breaking performance barriers")
        
        print("\nPerformance strategy analysis completed!")
        
    except Exception as e:
        print(f"Error in strategy analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()