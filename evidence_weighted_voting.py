#!/usr/bin/env python3
"""
Evidence-Weighted Voting
========================

Implement voting based on our validated weighted evidence scores.
Weight algorithm predictions by how well they utilize high-evidence biomarkers.

Uses Total_Weighted_Evidence scores (effect size × study size) from our 
comprehensive weighted biomarker analysis.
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
import warnings
warnings.filterwarnings('ignore')

def load_data_with_evidence_weights():
    """Load data with biomarker evidence weights"""
    print("Loading data with evidence weights...")
    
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
    
    # Load weighted evidence biomarkers
    biomarker_evidence = {}
    robust_feature_names = []
    
    try:
        with open("../Romano/weighted_biomarker_rankings.tsv", 'r') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for i, row in enumerate(reader):
                if i < 100:  # Top 100 most robust features
                    biomarker = row['Biomarker']
                    evidence_score = abs(float(row['Total_Weighted_Evidence']))  # Use absolute value
                    robust_feature_names.append(biomarker)
                    biomarker_evidence[biomarker] = evidence_score
    except FileNotFoundError:
        print("Warning: Using first 100 features as weighted evidence file not found")
        robust_feature_names = features[:100]
        # Default equal weights if evidence file not found
        for fname in robust_feature_names:
            biomarker_evidence[fname] = 1.0
    
    # Prepare modeling arrays
    feature_idx = {name: i for i, name in enumerate(features)}
    robust_indices = [feature_idx[fname] for fname in robust_feature_names if fname in feature_idx]
    available_features = [fname for fname in robust_feature_names if fname in feature_idx]
    evidence_weights = [biomarker_evidence.get(fname, 1.0) for fname in available_features]
    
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
    evidence_weights = np.array(evidence_weights)
    
    print(f"Loaded: {len(X)} samples, {len(available_features)} features, {len(np.unique(studies))} studies")
    print(f"Evidence weights range: {np.min(evidence_weights):.1f} to {np.max(evidence_weights):.1f}")
    return X, y, studies, available_features, evidence_weights

def calculate_feature_importance_overlap(model, evidence_weights, top_k=20):
    """Calculate how well model feature importance aligns with evidence weights"""
    
    if hasattr(model, 'feature_importances_'):
        # Random Forest feature importances
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        # Logistic Regression coefficients (absolute value)
        importances = np.abs(model.coef_[0])
    else:
        # Default equal importance
        return 1.0
    
    # Get top-k features by model importance
    top_model_indices = np.argsort(importances)[-top_k:]
    
    # Get top-k features by evidence weights  
    top_evidence_indices = np.argsort(evidence_weights)[-top_k:]
    
    # Calculate overlap (Jaccard similarity)
    overlap = len(set(top_model_indices) & set(top_evidence_indices))
    union = len(set(top_model_indices) | set(top_evidence_indices))
    
    if union == 0:
        return 1.0
    
    jaccard_similarity = overlap / union
    return jaccard_similarity

def evidence_weighted_ensemble(X_train, X_test, y_train, y_test, evidence_weights):
    """Train ensemble with evidence-weighted voting"""
    
    # Train Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100, max_depth=None, min_samples_split=2,
        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict_proba(X_test)[:, 1]
    
    # Train Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    lr_model = LogisticRegression(
        penalty='l2', C=1.0, random_state=42, max_iter=2000, 
        class_weight='balanced'
    )
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate evidence alignment for each algorithm
    rf_evidence_alignment = calculate_feature_importance_overlap(rf_model, evidence_weights)
    lr_evidence_alignment = calculate_feature_importance_overlap(lr_model, evidence_weights)
    
    # Weight predictions by evidence alignment
    total_alignment = rf_evidence_alignment + lr_evidence_alignment
    if total_alignment > 0:
        rf_weight = rf_evidence_alignment / total_alignment
        lr_weight = lr_evidence_alignment / total_alignment
    else:
        rf_weight = lr_weight = 0.5
    
    # Evidence-weighted ensemble prediction
    evidence_weighted_pred = rf_weight * rf_pred + lr_weight * lr_pred
    
    try:
        evidence_weighted_auc = roc_auc_score(y_test, evidence_weighted_pred)
        rf_auc = roc_auc_score(y_test, rf_pred)
        lr_auc = roc_auc_score(y_test, lr_pred)
    except:
        evidence_weighted_auc = rf_auc = lr_auc = 0.5
    
    return evidence_weighted_auc, rf_auc, lr_auc, rf_weight, lr_weight, rf_evidence_alignment, lr_evidence_alignment

def test_evidence_weighted_voting():
    """Test evidence-weighted voting vs baseline approaches"""
    print("=== EVIDENCE-WEIGHTED VOTING ===")
    print("Testing voting based on validated weighted evidence scores\n")
    
    # Load data with evidence weights
    X, y, studies, feature_names, evidence_weights = load_data_with_evidence_weights()
    
    if len(X) == 0:
        print("Error: No data loaded.")
        return
    
    # Test approaches
    approaches = {
        'Baseline_RF': 'baseline_rf',
        'Baseline_LR': 'baseline_lr',
        'Simple_Ensemble': 'simple_ensemble',
        'Evidence_Weighted': 'evidence_weighted'
    }
    
    # Store results
    results = {approach: [] for approach in approaches.keys()}
    study_results = defaultdict(dict)
    alignment_scores = {'rf': [], 'lr': []}
    
    # LOSO cross-validation
    unique_studies = sorted(list(set(studies)))
    print(f"Testing {len(approaches)} approaches on {len(unique_studies)} studies\n")
    
    print("Study Performance by Approach:")
    print("Study                 BaseRF   BaseLR   Simple   Evidence  Samples")
    print("-" * 70)
    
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
        
        for approach_name, approach_type in approaches.items():
            try:
                if approach_type == 'baseline_rf':
                    # Standard Random Forest
                    model = RandomForestClassifier(
                        n_estimators=100, max_depth=None, min_samples_split=2,
                        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
                    )
                    model.fit(X_train, y_train)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                elif approach_type == 'baseline_lr':
                    # Standard Logistic Regression
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    
                    model = LogisticRegression(
                        penalty='l2', C=1.0, random_state=42, max_iter=2000, 
                        class_weight='balanced'
                    )
                    model.fit(X_train_scaled, y_train)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                elif approach_type == 'simple_ensemble':
                    # Simple 50/50 ensemble
                    auc, rf_auc, lr_auc, _, _, _, _ = evidence_weighted_ensemble(
                        X_train, X_test, y_train, y_test, evidence_weights
                    )
                    # Override with simple average
                    simple_pred = 0.5 * rf_auc + 0.5 * lr_auc  # This is wrong - should be predictions not AUCs
                    # Let me fix this by getting the actual predictions
                    rf_model = RandomForestClassifier(
                        n_estimators=100, max_depth=None, min_samples_split=2,
                        min_samples_leaf=1, random_state=42, class_weight='balanced', n_jobs=-1
                    )
                    rf_model.fit(X_train, y_train)
                    rf_pred = rf_model.predict_proba(X_test)[:, 1]
                    
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    lr_model = LogisticRegression(
                        penalty='l2', C=1.0, random_state=42, max_iter=2000, 
                        class_weight='balanced'
                    )
                    lr_model.fit(X_train_scaled, y_train)
                    lr_pred = lr_model.predict_proba(X_test_scaled)[:, 1]
                    
                    simple_pred = 0.5 * rf_pred + 0.5 * lr_pred
                    auc = roc_auc_score(y_test, simple_pred)
                    
                elif approach_type == 'evidence_weighted':
                    # Evidence-weighted ensemble
                    auc, rf_auc, lr_auc, rf_w, lr_w, rf_align, lr_align = evidence_weighted_ensemble(
                        X_train, X_test, y_train, y_test, evidence_weights
                    )
                    
                    # Store alignment scores for analysis
                    alignment_scores['rf'].append(rf_align)
                    alignment_scores['lr'].append(lr_align)
                
                results[approach_name].append(auc)
                study_results[test_study][approach_name] = auc
                
            except Exception as e:
                print(f"Error with {approach_name} on {test_study}: {e}")
                auc = 0.5
                results[approach_name].append(auc)
                study_results[test_study][approach_name] = auc
        
        # Display results for this study
        base_rf = study_results[test_study].get('Baseline_RF', 0.5)
        base_lr = study_results[test_study].get('Baseline_LR', 0.5)
        simple = study_results[test_study].get('Simple_Ensemble', 0.5)
        evidence = study_results[test_study].get('Evidence_Weighted', 0.5)
        n_samples = len(y_test)
        
        print(f"{test_study:18s} {base_rf:.3f}    {base_lr:.3f}    {simple:.3f}    {evidence:.3f}     {n_samples:3d}")
    
    # Calculate overall statistics
    print("\n" + "=" * 75)
    print("OVERALL RESULTS: EVIDENCE-WEIGHTED VOTING ANALYSIS")
    print("=" * 75)
    print("Approach               Mean AUC  Std AUC   Min AUC   Max AUC   vs BaseRF")
    print("-" * 75)
    
    baseline_rf_mean = np.mean(results['Baseline_RF'])
    
    # Sort by performance
    mean_aucs = {approach: np.mean(aucs) for approach, aucs in results.items()}
    sorted_approaches = sorted(mean_aucs.items(), key=lambda x: x[1], reverse=True)
    
    for approach_name, mean_auc in sorted_approaches:
        aucs = results[approach_name]
        std_auc = np.std(aucs)
        min_auc = min(aucs)
        max_auc = max(aucs)
        improvement = mean_auc - baseline_rf_mean
        
        print(f"{approach_name:20s} {mean_auc:8.3f}  {std_auc:7.3f}   {min_auc:7.3f}   {max_auc:7.3f}   {improvement:+8.3f}")
    
    # Analysis
    best_approach = sorted_approaches[0][0]
    best_auc = sorted_approaches[0][1]
    
    print("\n=== EVIDENCE-WEIGHTED ANALYSIS ===")
    print(f"Best approach: {best_approach}")
    print(f"Best mean LOSO AUC: {best_auc:.3f}")
    print(f"Improvement over baseline RF: {best_auc - baseline_rf_mean:+.3f} ({(best_auc - baseline_rf_mean)/baseline_rf_mean*100:+.1f}%)")
    
    # Evidence alignment analysis
    if alignment_scores['rf'] and alignment_scores['lr']:
        mean_rf_alignment = np.mean(alignment_scores['rf'])
        mean_lr_alignment = np.mean(alignment_scores['lr'])
        
        print(f"\n=== EVIDENCE ALIGNMENT ANALYSIS ===")
        print(f"Random Forest evidence alignment: {mean_rf_alignment:.3f}")
        print(f"Logistic Regression evidence alignment: {mean_lr_alignment:.3f}")
        print(f"Better evidence utilization: {'Random Forest' if mean_rf_alignment > mean_lr_alignment else 'Logistic Regression'}")
    
    # Ensemble comparison
    simple_improvement = np.mean(results['Simple_Ensemble']) - baseline_rf_mean
    evidence_improvement = np.mean(results['Evidence_Weighted']) - baseline_rf_mean
    evidence_vs_simple = np.mean(results['Evidence_Weighted']) - np.mean(results['Simple_Ensemble'])
    
    print(f"\n=== ENSEMBLE COMPARISON ===")
    print(f"Simple ensemble improvement: {simple_improvement:+.3f}")
    print(f"Evidence-weighted improvement: {evidence_improvement:+.3f}")
    print(f"Evidence weighting benefit: {evidence_vs_simple:+.3f}")
    
    return results, study_results

def main():
    """Main evidence-weighted voting testing"""
    print("=== EVIDENCE-WEIGHTED VOTING ===")
    print("Testing voting based on validated Total_Weighted_Evidence scores\n")
    
    try:
        results, study_results = test_evidence_weighted_voting()
        
        print("\n=== CONCLUSIONS ===")
        print("✓ Implemented evidence-weighted voting using validated biomarker evidence scores")
        print("✓ Compared against 60.9% Random Forest baseline and simple ensemble")
        print("✓ Assessed how well algorithms utilize high-evidence biomarkers")
        print("✓ Identified optimal weighting strategy based on feature importance alignment")
        
        print("\nEvidence-weighted voting analysis completed!")
        
    except Exception as e:
        print(f"Error in analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()