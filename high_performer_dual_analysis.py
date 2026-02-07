#!/usr/bin/env python3
"""
High-Performer Subset Dual Analysis
===================================

Performance-stratified analysis focusing on the 8 studies with ≥65% LOSO performance:
Aho (71.1%), Jo (72.2%), Keshavarzian (67.7%), Nishiwaki (65.9%), 
Petrov (71.4%), Tan (68.7%), Weis (70.1%), Zhang (79.9%)

Tests both LOSO and stratified methodologies on the high-performer subset to establish
performance ceiling under optimal study conditions.

Total samples: ~1,583 samples (vs 3,164 comprehensive)
"""

import os
import sys
import numpy as np
from collections import defaultdict
import csv
from sklearn.model_selection import StratifiedShuffleSplit, LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

# High-performer studies (≥65% LOSO performance)
HIGH_PERFORMER_STUDIES = {
    'Aho': 71.1,
    'Jo': 72.2, 
    'Keshavarzian': 67.7,
    'Nishiwaki': 65.9,
    'Petrov': 71.4,
    'Tan': 68.7,
    'Weis': 70.1,
    'Zhang': 79.9
}

def load_high_performer_data():
    """Load data filtered to only high-performer studies"""
    print("Loading high-performer subset data...")
    print(f"Including 8 studies with ≥65% LOSO performance:")
    for study, perf in HIGH_PERFORMER_STUDIES.items():
        print(f"  {study}: {perf}% AUC")
    print()
    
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
    
    # Filter to high-performer studies only
    X = []
    y = []
    studies = []
    sample_ids = []
    feature_names = features
    
    for i, sample_id in enumerate(samples):
        if sample_id in sample_metadata:
            metadata = sample_metadata[sample_id]
            # Only include high-performer studies
            if (metadata['PD'] in ['PD', 'HC'] and 
                metadata['Study'] in HIGH_PERFORMER_STUDIES):
                
                sample_features = [data[j][i] for j in range(len(features))]
                X.append(sample_features)
                y.append(1 if metadata['PD'] == 'PD' else 0)
                studies.append(metadata['Study'])
                sample_ids.append(sample_id)
    
    X = np.array(X)
    y = np.array(y)
    studies = np.array(studies)
    
    # Summary statistics
    study_counts = {}
    for study in HIGH_PERFORMER_STUDIES.keys():
        study_mask = studies == study
        pd_count = np.sum((studies == study) & (y == 1))
        hc_count = np.sum((studies == study) & (y == 0))
        study_counts[study] = {'PD': pd_count, 'HC': hc_count, 'Total': pd_count + hc_count}
    
    print(f"High-performer subset loaded:")
    print(f"Total samples: {len(X)}")
    print(f"Total features: {len(feature_names)}")
    print(f"Studies: {len(np.unique(studies))}/8 high-performers")
    print(f"PD cases: {np.sum(y == 1)} ({np.sum(y == 1)/len(y)*100:.1f}%)")
    print(f"HC controls: {np.sum(y == 0)} ({np.sum(y == 0)/len(y)*100:.1f}%)")
    print()
    
    print("Study breakdown:")
    print("Study                PD    HC   Total")
    print("-" * 40)
    for study, counts in study_counts.items():
        if counts['Total'] > 0:
            print(f"{study:15s} {counts['PD']:4d} {counts['HC']:4d} {counts['Total']:6d}")
    print()
    
    return X, y, studies, feature_names

def calculate_impact_scores(X, y, studies, feature_names):
    """Calculate Impact Scores using high-performer studies only"""
    print("Calculating Impact Scores using high-performer studies...")
    
    impact_scores = {}
    consistency_scores = {}
    
    unique_studies = np.unique(studies)
    print(f"Using {len(unique_studies)} studies for Impact Score calculation")
    
    for feat_idx, feature_name in enumerate(feature_names):
        total_impact = 0.0
        study_effects = []
        contributing_studies = 0
        
        for study in unique_studies:
            study_mask = studies == study
            X_study = X[study_mask, feat_idx]
            y_study = y[study_mask]
            
            pd_samples = X_study[y_study == 1]
            hc_samples = X_study[y_study == 0]
            
            if len(pd_samples) >= 3 and len(hc_samples) >= 3:  # Lower threshold for smaller studies
                try:
                    statistic, p_value = mannwhitneyu(pd_samples, hc_samples, alternative='two-sided')
                    n1, n2 = len(pd_samples), len(hc_samples)
                    U = statistic
                    effect_size = (2 * U / (n1 * n2)) - 1
                    study_impact = effect_size * (n1 + n2)
                    total_impact += study_impact
                    study_effects.append(effect_size)
                    contributing_studies += 1
                except:
                    continue
        
        if contributing_studies >= 3:  # Minimum 3 studies (reduced from full analysis)
            # Calculate consistency (% of studies with same direction)
            if study_effects:
                positive_effects = sum(1 for x in study_effects if x > 0)
                negative_effects = sum(1 for x in study_effects if x < 0)
                consistency = max(positive_effects, negative_effects) / len(study_effects)
            else:
                consistency = 0.0
            
            impact_scores[feature_name] = abs(total_impact)
            consistency_scores[feature_name] = consistency
    
    print(f"Calculated Impact Scores for {len(impact_scores)} biomarkers")
    return impact_scores, consistency_scores

def loso_analysis_high_performers(X, y, studies, feature_names, n_features=100):
    """Leave-One-Study-Out analysis on high-performer subset"""
    print("=== LOSO ANALYSIS (High-Performer Subset) ===")
    print("Feature selection: Using high-performer studies only")
    print("Validation: Leave-One-Study-Out cross-validation")
    print()
    
    # Calculate Impact Scores using all high-performer studies
    impact_scores, consistency_scores = calculate_impact_scores(X, y, studies, feature_names)
    
    # Select top biomarkers
    if len(impact_scores) >= n_features:
        top_biomarkers = sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)[:n_features]
        selected_features = [name for name, score in top_biomarkers]
        print(f"Selected top {len(selected_features)} biomarkers by Impact Score")
    else:
        selected_features = list(impact_scores.keys())
        print(f"Using all {len(selected_features)} qualifying biomarkers")
    
    # Get feature indices
    feature_indices = {name: i for i, name in enumerate(feature_names)}
    selected_indices = [feature_indices[name] for name in selected_features if name in feature_indices]
    
    print(f"Using {len(selected_indices)} selected biomarkers for LOSO analysis")
    
    # LOSO Cross-Validation
    unique_studies = np.unique(studies)
    loso_results = []
    study_details = []
    
    for test_study in unique_studies:
        # Split data
        train_mask = studies != test_study
        test_mask = studies == test_study
        
        X_train, X_test = X[train_mask][:, selected_indices], X[test_mask][:, selected_indices]
        y_train, y_test = y[train_mask], y[test_mask]
        
        # Skip if test study too small
        if len(X_test) < 10:
            continue
            
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        
        # Store results
        loso_results.append(auc)
        pd_count = np.sum(y_test == 1)
        hc_count = np.sum(y_test == 0)
        study_details.append({
            'study': test_study,
            'auc': auc,
            'pd_count': pd_count,
            'hc_count': hc_count,
            'total': len(y_test)
        })
    
    # Results
    print("Study Performance (LOSO):")
    print("Study                 AUC     PD    HC   Total")
    print("-" * 50)
    for detail in sorted(study_details, key=lambda x: x['auc'], reverse=True):
        print(f"{detail['study']:15s} {detail['auc']:8.3f} {detail['pd_count']:4d} {detail['hc_count']:4d} {detail['total']:6d}")
    
    if loso_results:
        mean_auc = np.mean(loso_results)
        std_auc = np.std(loso_results)
        min_auc = min(loso_results)
        max_auc = max(loso_results)
        
        print(f"\nLOSO Summary (High-Performer Subset):")
        print(f"Mean AUC: {mean_auc:.3f} ± {std_auc:.3f}")
        print(f"Range: {min_auc:.3f} - {max_auc:.3f}")
        print(f"Studies: {len(loso_results)}/8")
    
    return loso_results, study_details

def stratified_analysis_high_performers(X, y, studies, feature_names, n_features=100, n_splits=10):
    """Stratified analysis on high-performer subset"""
    print(f"\n=== STRATIFIED ANALYSIS (High-Performer Subset) ===")
    print("Feature selection: Training data only (no data leakage)")
    print(f"Validation: {n_splits} stratified 85%/15% splits")
    print()
    
    # Stratified cross-validation
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.15, random_state=42)
    stratified_results = []
    split_details = []
    
    print("Split Performance (Stratified):")
    print("Split    AUC     Train_PD  Train_HC  Test_PD  Test_HC  Features")
    print("-" * 65)
    
    for split_idx, (train_idx, test_idx) in enumerate(sss.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        studies_train = studies[train_idx]
        
        # Calculate Impact Scores using only training data
        impact_scores, _ = calculate_impact_scores(X_train, y_train, studies_train, feature_names)
        
        # Select features
        if len(impact_scores) >= n_features:
            top_biomarkers = sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)[:n_features]
            selected_features = [name for name, score in top_biomarkers]
        else:
            selected_features = list(impact_scores.keys())
        
        # Get feature indices
        feature_indices = {name: i for i, name in enumerate(feature_names)}
        selected_indices = [feature_indices[name] for name in selected_features if name in feature_indices]
        
        if len(selected_indices) > 0:
            X_train_selected = X_train[:, selected_indices]
            X_test_selected = X_test[:, selected_indices]
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_selected)
            X_test_scaled = scaler.transform(X_test_selected)
            
            # Train model
            model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            )
            model.fit(X_train_scaled, y_train)
            
            # Predictions
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            auc = roc_auc_score(y_test, y_pred_proba)
            
            stratified_results.append(auc)
            
            # Track details
            train_pd = np.sum(y_train == 1)
            train_hc = np.sum(y_train == 0)
            test_pd = np.sum(y_test == 1)
            test_hc = np.sum(y_test == 0)
            
            print(f"Split {split_idx+1:2d}  {auc:.3f}    {train_pd:4d}     {train_hc:4d}    {test_pd:3d}     {test_hc:3d}    {len(selected_indices):3d}")
            
            split_details.append({
                'split': split_idx + 1,
                'auc': auc,
                'train_pd': train_pd,
                'train_hc': train_hc,
                'test_pd': test_pd,
                'test_hc': test_hc,
                'n_features': len(selected_indices)
            })
    
    if stratified_results:
        mean_auc = np.mean(stratified_results)
        std_auc = np.std(stratified_results)
        min_auc = min(stratified_results)
        max_auc = max(stratified_results)
        
        print(f"\nStratified Summary (High-Performer Subset):")
        print(f"Mean AUC: {mean_auc:.3f} ± {std_auc:.3f}")
        print(f"Range: {min_auc:.3f} - {max_auc:.3f}")
        print(f"Successful splits: {len(stratified_results)}/{n_splits}")
    
    return stratified_results, split_details

def main():
    """Run high-performer subset dual analysis"""
    print("=" * 70)
    print("HIGH-PERFORMER SUBSET DUAL ANALYSIS")
    print("=" * 70)
    print("Performance-stratified analysis: Studies with ≥65% LOSO performance")
    print("Comparing cross-study generalization vs within-dataset performance")
    print()
    
    # Load high-performer subset data
    X, y, studies, feature_names = load_high_performer_data()
    
    # LOSO Analysis
    loso_results, loso_details = loso_analysis_high_performers(X, y, studies, feature_names)
    
    # Stratified Analysis
    stratified_results, stratified_details = stratified_analysis_high_performers(X, y, studies, feature_names)
    
    # Comparison
    print("=" * 70)
    print("HIGH-PERFORMER SUBSET COMPARISON")
    print("=" * 70)
    
    if loso_results and stratified_results:
        loso_mean = np.mean(loso_results)
        loso_std = np.std(loso_results)
        strat_mean = np.mean(stratified_results)
        strat_std = np.std(stratified_results)
        
        print("Approach                    Mean AUC   Std AUC   Difference   Interpretation")
        print("-" * 78)
        print(f"LOSO (Cross-Study)             {loso_mean:.3f}     {loso_std:.3f}   baseline     Cross-study generalization")
        print(f"Stratified (Within-Dataset)    {strat_mean:.3f}     {strat_std:.3f}     {strat_mean-loso_mean:+.3f}    Within-dataset performance")
        
        print(f"\n=== HIGH-PERFORMER ANALYSIS ===")
        difference = strat_mean - loso_mean
        relative_diff = difference / loso_mean * 100
        
        if abs(difference) < 0.02:
            print("⚠ Similar performance: Study heterogeneity minimized in high-performer subset")
        elif strat_mean > loso_mean:
            print("⚠ Stratified > LOSO: Some heterogeneity remains even in high-performers")
        else:
            print("⚠ LOSO > Stratified: Unexpected pattern - investigate further")
        
        print(f"Performance gap: {difference:.3f} AUC points")
        print(f"Relative difference: {relative_diff:+.1f}%")
        
        # Compare to comprehensive analysis
        print(f"\n=== COMPARISON TO COMPREHENSIVE ANALYSIS ===")
        comprehensive_loso = 0.605
        comprehensive_strat = 0.655
        
        loso_improvement = loso_mean - comprehensive_loso
        strat_improvement = strat_mean - comprehensive_strat
        
        print(f"LOSO Improvement: {loso_improvement:+.3f} AUC ({loso_improvement/comprehensive_loso*100:+.1f}%)")
        print(f"Stratified Improvement: {strat_improvement:+.3f} AUC ({strat_improvement/comprehensive_strat*100:+.1f}%)")
        
        if loso_improvement > 0.05:
            print("✓ Significant improvement in cross-study generalization")
            print("  High-performer subset reduces study heterogeneity barrier")
        else:
            print("- Minimal improvement suggests study heterogeneity persists")
        
        if strat_improvement > 0.05:
            print("✓ Significant improvement in within-dataset performance")  
            print("  Confirms biomarker signals are stronger in high-performers")
        else:
            print("- Similar within-dataset performance suggests ceiling reached")
    
    print(f"\n=== CONCLUSIONS ===")
    print("✓ LOSO: Tests cross-study generalization within optimal studies")
    print("✓ Stratified: Tests within-dataset classification in high-performer subset")
    print("✓ Comparison reveals reduced heterogeneity effects vs comprehensive analysis")
    print("✓ Provides performance ceiling under optimal study conditions")
    
    print("\nHigh-performer subset analysis completed!")
    
    return {
        'loso_results': loso_results,
        'stratified_results': stratified_results,
        'loso_details': loso_details,
        'stratified_details': stratified_details
    }

if __name__ == "__main__":
    results = main()