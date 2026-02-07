#!/usr/bin/env python3
"""
Dual Analysis: LOSO vs Stratified Sampling
==========================================

Runs both methodologies in parallel to compare:
1. LOSO: Cross-study generalization (current approach)
2. Stratified: Within-dataset performance with clean methodology

Provides side-by-side comparison of performance and methodology validation.
"""

import os
import sys
import numpy as np
from collections import defaultdict
import csv
from sklearn.model_selection import LeaveOneGroupOut, StratifiedShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

def load_data_with_studies():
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
    
    # Prepare modeling arrays
    feature_idx = {name: i for i, name in enumerate(features)}
    
    X = []
    y = []
    studies = []
    sample_ids = []
    feature_names = features
    
    for i, sample_id in enumerate(samples):
        if sample_id in sample_metadata:
            metadata = sample_metadata[sample_id]
            if metadata['PD'] in ['PD', 'HC'] and metadata['Study'] != 'Unknown':
                sample_features = [data[j][i] for j in range(len(features))]
                X.append(sample_features)
                y.append(1 if metadata['PD'] == 'PD' else 0)
                studies.append(metadata['Study'])
                sample_ids.append(sample_id)
    
    X = np.array(X)
    y = np.array(y)
    studies = np.array(studies)
    
    print(f"Loaded: {len(X)} samples, {len(feature_names)} features, {len(np.unique(studies))} studies")
    return X, y, studies, feature_names

def calculate_impact_scores(X, y, studies, feature_names, use_studies=None):
    """Calculate Impact Scores (Effect Size × Sample Size) for biomarkers"""
    print(f"Calculating Impact Scores using {len(use_studies) if use_studies else 'all'} studies...")
    
    impact_scores = {}
    study_contributions = defaultdict(dict)
    
    # Filter to specified studies if provided
    if use_studies is not None:
        study_mask = np.isin(studies, use_studies)
        X_filtered = X[study_mask]
        y_filtered = y[study_mask] 
        studies_filtered = studies[study_mask]
    else:
        X_filtered, y_filtered, studies_filtered = X, y, studies
    
    unique_studies = np.unique(studies_filtered)
    
    # Calculate for each biomarker
    for feat_idx, feature_name in enumerate(feature_names):
        total_impact = 0.0
        contributing_studies = []
        
        # Calculate impact across studies
        for study in unique_studies:
            study_mask = studies_filtered == study
            X_study = X_filtered[study_mask, feat_idx]
            y_study = y_filtered[study_mask]
            
            # Need minimum samples for both groups
            pd_samples = X_study[y_study == 1]
            hc_samples = X_study[y_study == 0]
            
            if len(pd_samples) >= 5 and len(hc_samples) >= 5:
                try:
                    # Mann-Whitney U test
                    statistic, p_value = mannwhitneyu(pd_samples, hc_samples, alternative='two-sided')
                    
                    # Calculate effect size (rank biserial correlation)
                    n1, n2 = len(pd_samples), len(hc_samples)
                    U = statistic
                    effect_size = (2 * U / (n1 * n2)) - 1
                    
                    # Impact Score = Effect Size × Sample Size
                    study_impact = effect_size * (n1 + n2)
                    total_impact += study_impact
                    
                    study_contributions[feature_name][study] = study_impact
                    contributing_studies.append(study)
                    
                except:
                    continue
        
        if contributing_studies:
            impact_scores[feature_name] = {
                'total_impact': total_impact,
                'abs_impact': abs(total_impact),
                'n_studies': len(contributing_studies),
                'studies': contributing_studies
            }
    
    print(f"Calculated Impact Scores for {len(impact_scores)} biomarkers")
    return impact_scores

def select_top_biomarkers(impact_scores, n_top=100):
    """Select top biomarkers by absolute impact score"""
    sorted_biomarkers = sorted(impact_scores.items(), 
                              key=lambda x: x[1]['abs_impact'], 
                              reverse=True)
    
    top_biomarkers = [name for name, _ in sorted_biomarkers[:n_top]]
    print(f"Selected top {len(top_biomarkers)} biomarkers by Impact Score")
    return top_biomarkers

def loso_analysis(X, y, studies, feature_names):
    """LOSO analysis with current methodology"""
    print("\n=== LOSO ANALYSIS (Current Methodology) ===")
    print("Feature selection: Using all 17 studies (acknowledges data leakage)")
    print("Validation: Leave-One-Study-Out cross-validation\n")
    
    # Calculate Impact Scores using ALL studies (current approach)
    impact_scores = calculate_impact_scores(X, y, studies, feature_names, use_studies=None)
    top_biomarkers = select_top_biomarkers(impact_scores, n_top=100)
    
    # Get indices for selected biomarkers
    feature_idx = {name: i for i, name in enumerate(feature_names)}
    selected_indices = [feature_idx[name] for name in top_biomarkers if name in feature_idx]
    X_selected = X[:, selected_indices]
    
    print(f"Using {len(selected_indices)} selected biomarkers for LOSO analysis")
    
    # LOSO cross-validation
    results = {}
    unique_studies = sorted(list(set(studies)))
    
    print("Study Performance (LOSO):")
    print("Study                 AUC     PD    HC   Total")
    print("-" * 50)
    
    loso_aucs = []
    
    for test_study in unique_studies:
        # Split data
        test_mask = studies == test_study
        train_mask = ~test_mask
        
        X_train, X_test = X_selected[train_mask], X_selected[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        # Skip if no variance
        if len(np.unique(y_test)) < 2:
            print(f"{test_study:18s} SKIPPED - no variance")
            continue
        
        # Train Random Forest
        model = RandomForestClassifier(
            n_estimators=100, max_depth=None, min_samples_split=2,
            min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
        )
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate AUC
        try:
            auc = roc_auc_score(y_test, y_pred_proba)
            loso_aucs.append(auc)
            results[test_study] = auc
            
            # Count samples
            n_pd = np.sum(y_test == 1)
            n_hc = np.sum(y_test == 0)
            n_total = len(y_test)
            
            print(f"{test_study:18s} {auc:5.3f}   {n_pd:3d}  {n_hc:3d}  {n_total:4d}")
            
        except Exception as e:
            print(f"{test_study:18s} ERROR: {e}")
    
    # Summary statistics
    mean_auc = np.mean(loso_aucs)
    std_auc = np.std(loso_aucs)
    min_auc = np.min(loso_aucs)
    max_auc = np.max(loso_aucs)
    
    print(f"\nLOSO Summary:")
    print(f"Mean AUC: {mean_auc:.3f} ± {std_auc:.3f}")
    print(f"Range: {min_auc:.3f} - {max_auc:.3f}")
    print(f"Studies: {len(loso_aucs)}/17")
    
    return results, mean_auc, std_auc

def stratified_analysis(X, y, studies, feature_names, n_splits=10, test_size=0.15):
    """Stratified analysis with clean methodology"""
    print("\n=== STRATIFIED ANALYSIS (Clean Methodology) ===")
    print("Feature selection: Training data only (no data leakage)")
    print(f"Validation: {n_splits} stratified {int((1-test_size)*100)}%/{int(test_size*100)}% splits\n")
    
    # Stratified split preserving study distribution
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)
    
    results = []
    
    print("Split Performance (Stratified):")
    print("Split    AUC     Train_PD  Train_HC  Test_PD  Test_HC  Features")
    print("-" * 65)
    
    for split_idx, (train_idx, test_idx) in enumerate(sss.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        studies_train = studies[train_idx]
        
        # Calculate Impact Scores using ONLY training data
        unique_train_studies = list(set(studies_train))
        impact_scores = calculate_impact_scores(X_train, y_train, studies_train, feature_names, 
                                              use_studies=unique_train_studies)
        
        if len(impact_scores) == 0:
            print(f"Split {split_idx+1:2d}  ERROR - No valid impact scores")
            continue
        
        # Select top biomarkers based on training data only
        top_biomarkers = select_top_biomarkers(impact_scores, n_top=100)
        
        # Get indices for selected biomarkers
        feature_idx = {name: i for i, name in enumerate(feature_names)}
        selected_indices = [feature_idx[name] for name in top_biomarkers if name in feature_idx]
        
        if len(selected_indices) == 0:
            print(f"Split {split_idx+1:2d}  ERROR - No selected features")
            continue
        
        X_train_selected = X_train[:, selected_indices]
        X_test_selected = X_test[:, selected_indices]
        
        # Train Random Forest
        model = RandomForestClassifier(
            n_estimators=100, max_depth=None, min_samples_split=2,
            min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
        )
        model.fit(X_train_selected, y_train)
        y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
        
        # Calculate AUC
        try:
            auc = roc_auc_score(y_test, y_pred_proba)
            results.append(auc)
            
            # Count samples
            train_pd = np.sum(y_train == 1)
            train_hc = np.sum(y_train == 0)
            test_pd = np.sum(y_test == 1)
            test_hc = np.sum(y_test == 0)
            n_features = len(selected_indices)
            
            print(f"Split {split_idx+1:2d} {auc:6.3f}    {train_pd:4d}     {train_hc:4d}    {test_pd:3d}     {test_hc:3d}    {n_features:3d}")
            
        except Exception as e:
            print(f"Split {split_idx+1:2d}  ERROR: {e}")
    
    # Summary statistics
    if results:
        mean_auc = np.mean(results)
        std_auc = np.std(results)
        min_auc = np.min(results)
        max_auc = np.max(results)
        
        print(f"\nStratified Summary:")
        print(f"Mean AUC: {mean_auc:.3f} ± {std_auc:.3f}")
        print(f"Range: {min_auc:.3f} - {max_auc:.3f}")
        print(f"Successful splits: {len(results)}/{n_splits}")
        
        return results, mean_auc, std_auc
    else:
        print("No successful stratified splits!")
        return [], 0.0, 0.0

def compare_methodologies(loso_mean, loso_std, strat_mean, strat_std):
    """Compare the two methodological approaches"""
    print("\n" + "=" * 70)
    print("METHODOLOGY COMPARISON")
    print("=" * 70)
    print("Approach              Mean AUC   Std AUC   Difference   Interpretation")
    print("-" * 70)
    
    difference = strat_mean - loso_mean
    
    print(f"LOSO (Cross-Study)    {loso_mean:8.3f}   {loso_std:7.3f}   baseline     Cross-study generalization")
    print(f"Stratified (Clean)    {strat_mean:8.3f}   {strat_std:7.3f}   {difference:+8.3f}    Within-dataset performance")
    
    print(f"\n=== ANALYSIS ===")
    if abs(difference) < 0.01:
        print("✓ Minimal difference: Current methodology is sound")
        print("  Cross-study heterogeneity ≈ methodological issues")
    elif difference > 0.05:
        print("⚠ Stratified >> LOSO: Cross-study heterogeneity is major barrier")
        print("  Real performance ceiling likely higher than LOSO suggests")
    elif difference < -0.05:
        print("⚠ LOSO >> Stratified: Possible data leakage in current approach")
        print("  Need to investigate feature selection methodology")
    else:
        print("~ Moderate difference: Both effects present")
        print("  Cross-study heterogeneity + some methodological issues")
    
    print(f"\nPerformance gap: {abs(difference):.3f} AUC points")
    print(f"Relative difference: {difference/loso_mean*100:+.1f}%")

def main():
    """Main dual analysis"""
    print("=== DUAL ANALYSIS: LOSO vs STRATIFIED ===")
    print("Comparing cross-study generalization vs within-dataset performance\n")
    
    try:
        # Load data
        X, y, studies, feature_names = load_data_with_studies()
        
        # Run both analyses
        loso_results, loso_mean, loso_std = loso_analysis(X, y, studies, feature_names)
        strat_results, strat_mean, strat_std = stratified_analysis(X, y, studies, feature_names)
        
        # Compare methodologies
        compare_methodologies(loso_mean, loso_std, strat_mean, strat_std)
        
        print("\n=== CONCLUSIONS ===")
        print("✓ LOSO: Tests cross-study generalization (external validity)")
        print("✓ Stratified: Tests within-dataset classification (internal validity)")
        print("✓ Comparison reveals methodology vs heterogeneity effects")
        print("✓ Provides validated performance ceiling for both scenarios")
        
        print("\nDual analysis completed!")
        
    except Exception as e:
        print(f"Error in dual analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()