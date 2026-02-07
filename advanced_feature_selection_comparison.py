#!/usr/bin/env python3
"""
Advanced Feature Selection Comparison
====================================

Tests three advanced feature selection methods to improve upon 65.5% stratified performance:

1. Advanced Feature Selection Methods (RFE, Mutual Information, LASSO)
2. Combined Score Approaches (Impact × Consistency, Multi-criteria)  
3. Functional Grouping (Family-level, pathway-based groupings)

Each approach tested separately using stratified validation.
"""

import os
import sys
import numpy as np
from collections import defaultdict
import csv
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif, SelectKBest
from sklearn.linear_model import LassoCV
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

def calculate_baseline_impact_scores(X, y, studies, feature_names):
    """Calculate baseline Impact Scores for comparison"""
    print("Calculating baseline Impact Scores...")
    
    impact_scores = {}
    consistency_scores = {}
    
    unique_studies = np.unique(studies)
    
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
            
            if len(pd_samples) >= 5 and len(hc_samples) >= 5:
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
        
        if contributing_studies >= 3:  # Minimum 3 studies
            # Calculate consistency (% of studies with same direction)
            if study_effects:
                positive_effects = sum(1 for x in study_effects if x > 0)
                negative_effects = sum(1 for x in study_effects if x < 0)
                consistency = max(positive_effects, negative_effects) / len(study_effects)
            else:
                consistency = 0.0
            
            impact_scores[feature_name] = abs(total_impact)
            consistency_scores[feature_name] = consistency
    
    print(f"Calculated baseline scores for {len(impact_scores)} biomarkers")
    return impact_scores, consistency_scores

def create_functional_groups(feature_names):
    """Create functional groups based on taxonomic families"""
    print("Creating functional groups based on taxonomic families...")
    
    # Extract family-level groupings from genus names
    family_groups = defaultdict(list)
    
    for feature_name in feature_names:
        # Try to infer family from genus name patterns
        if 'g__' in feature_name:
            genus = feature_name.replace('g__', '')
            
            # Common family groupings based on known taxonomy
            family_mappings = {
                # Lachnospiraceae family
                'Lachnospiraceae': ['Agathobacter', 'Roseburia', 'Fusicatenibacter', 'Lachnospira', 
                                   'Anaerostipes', 'Coprococcus', 'Dorea', 'Lachnoclostridium'],
                
                # Ruminococcaceae family  
                'Ruminococcaceae': ['Ruminococcus', 'Ruminococcus_A', 'Ruminococcus_B', 'Ruminococcus_C',
                                   'Ruminococcus_D', 'Faecalibacterium', 'Subdoligranulum'],
                
                # Bacteroidaceae family
                'Bacteroidaceae': ['Bacteroides'],
                
                # Rikenellaceae family
                'Rikenellaceae': ['Alistipes'],
                
                # Akkermansiaceae family
                'Akkermansiaceae': ['Akkermansia'],
                
                # Bifidobacteriaceae family
                'Bifidobacteriaceae': ['Bifidobacterium'],
                
                # Enterobacteriaceae family
                'Enterobacteriaceae': ['Escherichia', 'Klebsiella', 'Enterobacter'],
                
                # Streptococcaceae family
                'Streptococcaceae': ['Streptococcus'],
                
                # Prevotellaceae family
                'Prevotellaceae': ['Prevotella']
            }
            
            # Assign to family group
            assigned = False
            for family, genera in family_mappings.items():
                if any(g in genus for g in genera):
                    family_groups[family].append(feature_name)
                    assigned = True
                    break
            
            # If not assigned to known family, create individual group
            if not assigned:
                family_groups[f"Individual_{genus}"].append(feature_name)
    
    # Only keep groups with multiple members or high-priority individuals
    filtered_groups = {}
    for family, members in family_groups.items():
        if len(members) > 1 or 'Individual_' not in family:
            filtered_groups[family] = members
    
    print(f"Created {len(filtered_groups)} functional groups")
    for family, members in list(filtered_groups.items())[:5]:
        print(f"  {family}: {len(members)} members")
    
    return filtered_groups

# Method 1: Advanced Feature Selection
def advanced_feature_selection_methods(X_train, y_train, X_test, y_test, feature_names, n_features=100):
    """Test RFE, Mutual Information, and LASSO feature selection"""
    results = {}
    
    # Method 1A: Recursive Feature Elimination (RFE)
    try:
        print("  Testing RFE...")
        rf_base = RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced', n_jobs=-1)
        rfe = RFE(estimator=rf_base, n_features_to_select=n_features, step=10)
        X_train_rfe = rfe.fit_transform(X_train, y_train)
        X_test_rfe = rfe.transform(X_test)
        
        model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
        model.fit(X_train_rfe, y_train)
        y_pred_proba = model.predict_proba(X_test_rfe)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        results['RFE'] = auc
        
        # Get selected features
        selected_features = [feature_names[i] for i, selected in enumerate(rfe.support_) if selected]
        print(f"    Selected {len(selected_features)} features, AUC: {auc:.3f}")
        
    except Exception as e:
        print(f"    RFE failed: {e}")
        results['RFE'] = 0.5
    
    # Method 1B: Mutual Information
    try:
        print("  Testing Mutual Information...")
        # Calculate mutual information scores
        mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
        
        # Select top features
        top_indices = np.argsort(mi_scores)[-n_features:]
        X_train_mi = X_train[:, top_indices]
        X_test_mi = X_test[:, top_indices]
        
        model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
        model.fit(X_train_mi, y_train)
        y_pred_proba = model.predict_proba(X_test_mi)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        results['Mutual_Information'] = auc
        
        selected_features = [feature_names[i] for i in top_indices]
        print(f"    Selected {len(selected_features)} features, AUC: {auc:.3f}")
        
    except Exception as e:
        print(f"    Mutual Information failed: {e}")
        results['Mutual_Information'] = 0.5
    
    # Method 1C: LASSO Selection
    try:
        print("  Testing LASSO selection...")
        # Use LASSO to select features
        lasso = LassoCV(cv=5, random_state=42, max_iter=1000)
        lasso.fit(X_train, y_train)
        
        # Get features with non-zero coefficients
        selected_mask = lasso.coef_ != 0
        if np.sum(selected_mask) == 0:
            # If no features selected, use top features by absolute coefficient
            selected_indices = np.argsort(np.abs(lasso.coef_))[-n_features:]
            X_train_lasso = X_train[:, selected_indices]
            X_test_lasso = X_test[:, selected_indices]
        else:
            X_train_lasso = X_train[:, selected_mask]
            X_test_lasso = X_test[:, selected_mask]
        
        model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
        model.fit(X_train_lasso, y_train)
        y_pred_proba = model.predict_proba(X_test_lasso)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        results['LASSO'] = auc
        
        print(f"    Selected {X_train_lasso.shape[1]} features, AUC: {auc:.3f}")
        
    except Exception as e:
        print(f"    LASSO failed: {e}")
        results['LASSO'] = 0.5
    
    return results

# Method 3: Combined Score Approaches  
def combined_score_approaches(X_train, y_train, X_test, y_test, studies_train, feature_names, n_features=100):
    """Test Impact × Consistency and Multi-criteria scoring"""
    results = {}
    
    # Calculate scores for training data
    impact_scores, consistency_scores = calculate_baseline_impact_scores(X_train, y_train, studies_train, feature_names)
    
    # Method 3A: Impact × Consistency
    try:
        print("  Testing Impact × Consistency...")
        combined_scores = {}
        for feature in impact_scores:
            if feature in consistency_scores:
                combined_scores[feature] = impact_scores[feature] * consistency_scores[feature]
        
        if len(combined_scores) >= n_features:
            top_features = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:n_features]
            selected_features = [name for name, _ in top_features]
            
            # Get feature indices
            feature_idx = {name: i for i, name in enumerate(feature_names)}
            selected_indices = [feature_idx[name] for name in selected_features if name in feature_idx]
            
            if len(selected_indices) > 0:
                X_train_combined = X_train[:, selected_indices]
                X_test_combined = X_test[:, selected_indices]
                
                model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
                model.fit(X_train_combined, y_train)
                y_pred_proba = model.predict_proba(X_test_combined)[:, 1]
                auc = roc_auc_score(y_test, y_pred_proba)
                results['Impact_x_Consistency'] = auc
                
                print(f"    Selected {len(selected_indices)} features, AUC: {auc:.3f}")
            else:
                results['Impact_x_Consistency'] = 0.5
        else:
            results['Impact_x_Consistency'] = 0.5
            
    except Exception as e:
        print(f"    Impact × Consistency failed: {e}")
        results['Impact_x_Consistency'] = 0.5
    
    # Method 3B: Multi-criteria (Impact + Consistency + Prevalence)
    try:
        print("  Testing Multi-criteria...")
        multi_criteria_scores = {}
        
        # Calculate prevalence (% non-zero samples)
        prevalence_scores = {}
        for feat_idx, feature_name in enumerate(feature_names):
            nonzero_count = np.sum(X_train[:, feat_idx] > 0)
            prevalence = nonzero_count / len(X_train)
            prevalence_scores[feature_name] = prevalence
        
        # Combine: Impact (0.5) + Consistency (0.3) + Prevalence (0.2)
        for feature in impact_scores:
            if feature in consistency_scores and feature in prevalence_scores:
                normalized_impact = impact_scores[feature] / max(impact_scores.values())
                consistency = consistency_scores[feature]
                prevalence = prevalence_scores[feature]
                
                multi_score = (0.5 * normalized_impact + 
                             0.3 * consistency + 
                             0.2 * prevalence)
                multi_criteria_scores[feature] = multi_score
        
        if len(multi_criteria_scores) >= n_features:
            top_features = sorted(multi_criteria_scores.items(), key=lambda x: x[1], reverse=True)[:n_features]
            selected_features = [name for name, _ in top_features]
            
            feature_idx = {name: i for i, name in enumerate(feature_names)}
            selected_indices = [feature_idx[name] for name in selected_features if name in feature_idx]
            
            if len(selected_indices) > 0:
                X_train_multi = X_train[:, selected_indices]
                X_test_multi = X_test[:, selected_indices]
                
                model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
                model.fit(X_train_multi, y_train)
                y_pred_proba = model.predict_proba(X_test_multi)[:, 1]
                auc = roc_auc_score(y_test, y_pred_proba)
                results['Multi_Criteria'] = auc
                
                print(f"    Selected {len(selected_indices)} features, AUC: {auc:.3f}")
            else:
                results['Multi_Criteria'] = 0.5
        else:
            results['Multi_Criteria'] = 0.5
            
    except Exception as e:
        print(f"    Multi-criteria failed: {e}")
        results['Multi_Criteria'] = 0.5
    
    return results

# Method 5: Functional Grouping
def functional_grouping_approach(X_train, y_train, X_test, y_test, studies_train, feature_names):
    """Test family-level functional grouping"""
    results = {}
    
    print("  Testing Functional Grouping...")
    
    try:
        # Create functional groups
        functional_groups = create_functional_groups(feature_names)
        
        # Calculate group-level features
        feature_idx = {name: i for i, name in enumerate(feature_names)}
        
        group_features_train = []
        group_features_test = []
        group_names = []
        
        for group_name, group_members in functional_groups.items():
            # Get indices for group members
            member_indices = [feature_idx[name] for name in group_members if name in feature_idx]
            
            if len(member_indices) > 0:
                # Sum abundances within functional group
                group_abundance_train = np.sum(X_train[:, member_indices], axis=1)
                group_abundance_test = np.sum(X_test[:, member_indices], axis=1)
                
                group_features_train.append(group_abundance_train)
                group_features_test.append(group_abundance_test)
                group_names.append(group_name)
        
        if len(group_features_train) > 0:
            X_train_grouped = np.column_stack(group_features_train)
            X_test_grouped = np.column_stack(group_features_test)
            
            model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
            model.fit(X_train_grouped, y_train)
            y_pred_proba = model.predict_proba(X_test_grouped)[:, 1]
            auc = roc_auc_score(y_test, y_pred_proba)
            results['Functional_Groups'] = auc
            
            print(f"    Created {len(group_names)} functional groups, AUC: {auc:.3f}")
        else:
            results['Functional_Groups'] = 0.5
            
    except Exception as e:
        print(f"    Functional Grouping failed: {e}")
        results['Functional_Groups'] = 0.5
    
    return results

def test_advanced_feature_selection():
    """Test all three advanced feature selection approaches"""
    print("=== ADVANCED FEATURE SELECTION COMPARISON ===")
    print("Testing methods to improve upon 65.5% stratified baseline\n")
    
    # Load data
    X, y, studies, feature_names = load_data_with_studies()
    
    # Stratified cross-validation
    sss = StratifiedShuffleSplit(n_splits=5, test_size=0.15, random_state=42)
    
    # Store results for all methods
    all_results = defaultdict(list)
    
    print("Testing Advanced Feature Selection Methods:\n")
    
    for split_idx, (train_idx, test_idx) in enumerate(sss.split(X, y)):
        print(f"=== Split {split_idx + 1}/5 ===")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        studies_train = studies[train_idx]
        
        # Baseline: Current Impact Score method
        print("Testing Baseline Impact Score...")
        impact_scores, _ = calculate_baseline_impact_scores(X_train, y_train, studies_train, feature_names)
        if len(impact_scores) >= 100:
            top_features = sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)[:100]
            selected_features = [name for name, _ in top_features]
            feature_idx = {name: i for i, name in enumerate(feature_names)}
            selected_indices = [feature_idx[name] for name in selected_features if name in feature_idx]
            
            X_train_baseline = X_train[:, selected_indices]
            X_test_baseline = X_test[:, selected_indices]
            
            model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
            model.fit(X_train_baseline, y_train)
            y_pred_proba = model.predict_proba(X_test_baseline)[:, 1]
            baseline_auc = roc_auc_score(y_test, y_pred_proba)
            all_results['Baseline_Impact'].append(baseline_auc)
            print(f"  Baseline AUC: {baseline_auc:.3f}")
        
        # Method 1: Advanced Feature Selection
        print("Method 1: Advanced Feature Selection")
        method1_results = advanced_feature_selection_methods(X_train, y_train, X_test, y_test, feature_names)
        for method, auc in method1_results.items():
            all_results[method].append(auc)
        
        # Method 3: Combined Scores
        print("Method 3: Combined Score Approaches")
        method3_results = combined_score_approaches(X_train, y_train, X_test, y_test, studies_train, feature_names)
        for method, auc in method3_results.items():
            all_results[method].append(auc)
        
        # Method 5: Functional Grouping
        print("Method 5: Functional Grouping")
        method5_results = functional_grouping_approach(X_train, y_train, X_test, y_test, studies_train, feature_names)
        for method, auc in method5_results.items():
            all_results[method].append(auc)
        
        print()
    
    # Calculate summary statistics
    print("\n" + "=" * 80)
    print("ADVANCED FEATURE SELECTION RESULTS")
    print("=" * 80)
    print("Method                    Mean AUC  Std AUC   Min AUC   Max AUC   vs Baseline")
    print("-" * 80)
    
    baseline_mean = np.mean(all_results['Baseline_Impact'])
    
    # Sort by performance
    method_means = {method: np.mean(aucs) for method, aucs in all_results.items()}
    sorted_methods = sorted(method_means.items(), key=lambda x: x[1], reverse=True)
    
    for method_name, mean_auc in sorted_methods:
        aucs = all_results[method_name]
        std_auc = np.std(aucs)
        min_auc = min(aucs)
        max_auc = max(aucs)
        improvement = mean_auc - baseline_mean
        
        print(f"{method_name:23s} {mean_auc:8.3f}  {std_auc:7.3f}   {min_auc:7.3f}   {max_auc:7.3f}   {improvement:+8.3f}")
    
    # Analysis
    best_method = sorted_methods[0][0]
    best_auc = sorted_methods[0][1]
    
    print(f"\n=== FEATURE SELECTION ANALYSIS ===")
    print(f"Best method: {best_method}")
    print(f"Best mean AUC: {best_auc:.3f}")
    print(f"Improvement over baseline: {best_auc - baseline_mean:+.3f} ({(best_auc - baseline_mean)/baseline_mean*100:+.1f}%)")
    
    if best_auc > baseline_mean + 0.01:
        print(f"✓ Significant improvement found with {best_method}")
        print(f"  New performance ceiling: {best_auc:.1f}%")
    else:
        print("- No significant improvement over current Impact Score method")
        print("  Current approach appears optimal for biomarker selection")
    
    return all_results

def main():
    """Main advanced feature selection testing"""
    print("=== ADVANCED FEATURE SELECTION COMPARISON ===")
    print("Testing methods to boost 65.5% stratified performance ceiling\n")
    
    try:
        results = test_advanced_feature_selection()
        
        print("\n=== CONCLUSIONS ===")
        print("✓ Method 1: Advanced selection (RFE, Mutual Info, LASSO)")
        print("✓ Method 3: Combined scores (Impact × Consistency, Multi-criteria)")  
        print("✓ Method 5: Functional grouping (Family-level aggregation)")
        print("✓ Systematic comparison against Impact Score baseline")
        
        print("\nAdvanced feature selection analysis completed!")
        
    except Exception as e:
        print(f"Error in analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()