#!/usr/bin/env python3
"""
Enhanced High-Performer Biomarker TSV Generator
===============================================

Creates an enhanced TSV file with both Effect Size and Impact Score for high-performer biomarkers.
Includes individual study effect sizes, mean effect sizes, and comprehensive Impact Score calculations.
"""

import os
import sys
import numpy as np
from collections import defaultdict
import csv
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

# High-performer studies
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
    print("Loading high-performer subset data for enhanced biomarker analysis...")
    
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
    
    print(f"High-performer data loaded: {len(X)} samples, {len(feature_names)} features, {len(np.unique(studies))} studies")
    return X, y, studies, feature_names

def calculate_enhanced_biomarker_scores(X, y, studies, feature_names):
    """Calculate enhanced biomarker scores with detailed effect sizes"""
    print("Calculating enhanced biomarker scores with Effect Size and Impact Score details...")
    
    biomarker_data = []
    unique_studies = np.unique(studies)
    
    print(f"Analyzing {len(feature_names)} biomarkers across {len(unique_studies)} high-performer studies")
    
    for feat_idx, feature_name in enumerate(feature_names):
        study_effects = []
        study_impacts = []
        study_sample_sizes = []
        study_names = []
        study_p_values = []
        
        total_weighted_impact = 0.0
        
        # Study-by-study analysis
        for study in unique_studies:
            study_mask = studies == study
            X_study = X[study_mask, feat_idx]
            y_study = y[study_mask]
            
            pd_samples = X_study[y_study == 1]
            hc_samples = X_study[y_study == 0]
            
            if len(pd_samples) >= 3 and len(hc_samples) >= 3:
                try:
                    statistic, p_value = mannwhitneyu(pd_samples, hc_samples, alternative='two-sided')
                    n1, n2 = len(pd_samples), len(hc_samples)
                    U = statistic
                    
                    # Effect size (rank biserial correlation)
                    effect_size = (2 * U / (n1 * n2)) - 1
                    
                    # Impact score (Effect Size × Sample Size)
                    study_impact = effect_size * (n1 + n2)
                    total_weighted_impact += study_impact
                    
                    study_effects.append(effect_size)
                    study_impacts.append(study_impact)
                    study_sample_sizes.append(n1 + n2)
                    study_names.append(study)
                    study_p_values.append(p_value)
                    
                except:
                    continue
        
        # Only include biomarkers present in at least 3 studies
        if len(study_effects) >= 3:
            # Calculate comprehensive statistics
            mean_effect_size = np.mean(study_effects)
            std_effect_size = np.std(study_effects)
            min_effect_size = min(study_effects)
            max_effect_size = max(study_effects)
            abs_mean_effect_size = abs(mean_effect_size)
            
            # Weighted consistency
            total_weight = sum(study_sample_sizes)
            weighted_positive = sum(size for size, effect in zip(study_sample_sizes, study_effects) if effect > 0)
            weighted_negative = sum(size for size, effect in zip(study_sample_sizes, study_effects) if effect < 0)
            
            if total_weight > 0:
                weighted_consistency = max(weighted_positive, weighted_negative) / total_weight
            else:
                weighted_consistency = 0.0
            
            # Simple consistency (% studies agreeing)
            positive_studies = sum(1 for x in study_effects if x > 0)
            negative_studies = sum(1 for x in study_effects if x < 0)
            simple_consistency = max(positive_studies, negative_studies) / len(study_effects)
            
            # Overall direction
            if weighted_positive > weighted_negative:
                overall_direction = "Increased"
                direction_symbol = "↑"
            else:
                overall_direction = "Decreased"  
                direction_symbol = "↓"
            
            # Total samples across studies
            total_samples = sum(study_sample_sizes)
            
            # P-value statistics
            mean_p_value = np.mean(study_p_values)
            min_p_value = min(study_p_values)
            
            # Individual study effect sizes (for detailed analysis)
            study_effect_details = []
            for i, (study, effect, impact, size, p_val) in enumerate(zip(study_names, study_effects, study_impacts, study_sample_sizes, study_p_values)):
                study_effect_details.append(f"{study}:{effect:.3f}")
            
            biomarker_data.append({
                'Biomarker': feature_name,
                'Mean_Effect_Size': mean_effect_size,
                'Std_Effect_Size': std_effect_size,
                'Min_Effect_Size': min_effect_size,
                'Max_Effect_Size': max_effect_size,
                'Abs_Mean_Effect_Size': abs_mean_effect_size,
                'Impact_Score': total_weighted_impact,
                'Abs_Impact_Score': abs(total_weighted_impact),
                'Direction': overall_direction,
                'Direction_Symbol': direction_symbol,
                'N_Studies': len(study_effects),
                'Weighted_Consistency': weighted_consistency,
                'Simple_Consistency': simple_consistency,
                'Total_Samples': total_samples,
                'Mean_P_Value': mean_p_value,
                'Min_P_Value': min_p_value,
                'Studies_List': ','.join(study_names),
                'Study_Effect_Sizes': ','.join(study_effect_details),
                'Individual_Impacts': ','.join([f"{study}:{impact:.1f}" for study, impact in zip(study_names, study_impacts)])
            })
    
    print(f"Calculated enhanced scores for {len(biomarker_data)} qualifying biomarkers")
    return biomarker_data

def create_enhanced_biomarker_tsv(biomarker_data, output_file):
    """Create enhanced biomarker TSV file with Effect Size and Impact Score details"""
    print(f"Creating enhanced biomarker TSV file: {output_file}")
    
    # Sort by absolute Impact Score
    biomarker_data.sort(key=lambda x: x['Abs_Impact_Score'], reverse=True)
    
    # Write to TSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = [
            'Biomarker', 'Direction_Symbol', 'Mean_Effect_Size', 'Std_Effect_Size', 
            'Min_Effect_Size', 'Max_Effect_Size', 'Abs_Mean_Effect_Size',
            'Impact_Score', 'Abs_Impact_Score', 'Direction', 'N_Studies',
            'Weighted_Consistency', 'Simple_Consistency', 'Total_Samples',
            'Mean_P_Value', 'Min_P_Value', 'Studies_List', 
            'Study_Effect_Sizes', 'Individual_Impacts'
        ]
        
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()
        
        for biomarker in biomarker_data:
            # Format numerical values
            formatted_biomarker = {
                'Biomarker': biomarker['Biomarker'],
                'Direction_Symbol': biomarker['Direction_Symbol'],
                'Mean_Effect_Size': f"{biomarker['Mean_Effect_Size']:.4f}",
                'Std_Effect_Size': f"{biomarker['Std_Effect_Size']:.4f}",
                'Min_Effect_Size': f"{biomarker['Min_Effect_Size']:.4f}",
                'Max_Effect_Size': f"{biomarker['Max_Effect_Size']:.4f}",
                'Abs_Mean_Effect_Size': f"{biomarker['Abs_Mean_Effect_Size']:.4f}",
                'Impact_Score': f"{biomarker['Impact_Score']:.2f}",
                'Abs_Impact_Score': f"{biomarker['Abs_Impact_Score']:.2f}",
                'Direction': biomarker['Direction'],
                'N_Studies': biomarker['N_Studies'],
                'Weighted_Consistency': f"{biomarker['Weighted_Consistency']:.4f}",
                'Simple_Consistency': f"{biomarker['Simple_Consistency']:.4f}",
                'Total_Samples': biomarker['Total_Samples'],
                'Mean_P_Value': f"{biomarker['Mean_P_Value']:.6f}",
                'Min_P_Value': f"{biomarker['Min_P_Value']:.6f}",
                'Studies_List': biomarker['Studies_List'],
                'Study_Effect_Sizes': biomarker['Study_Effect_Sizes'],
                'Individual_Impacts': biomarker['Individual_Impacts']
            }
            writer.writerow(formatted_biomarker)
    
    print(f"Successfully created {output_file} with {len(biomarker_data)} biomarkers")
    
    # Summary statistics
    print(f"\nEnhanced Biomarker Summary Statistics:")
    print(f"Total qualifying biomarkers: {len(biomarker_data)}")
    
    decreased_count = sum(1 for b in biomarker_data if b['Direction'] == 'Decreased')
    increased_count = sum(1 for b in biomarker_data if b['Direction'] == 'Increased')
    print(f"Decreased in PD: {decreased_count} ({decreased_count/len(biomarker_data)*100:.1f}%)")
    print(f"Increased in PD: {increased_count} ({increased_count/len(biomarker_data)*100:.1f}%)")
    
    # Effect size statistics
    all_abs_effects = [b['Abs_Mean_Effect_Size'] for b in biomarker_data]
    mean_abs_effect = np.mean(all_abs_effects)
    median_abs_effect = np.median(all_abs_effects)
    max_abs_effect = max(all_abs_effects)
    
    print(f"\nEffect Size Statistics:")
    print(f"Mean absolute effect size: {mean_abs_effect:.4f}")
    print(f"Median absolute effect size: {median_abs_effect:.4f}")
    print(f"Maximum absolute effect size: {max_abs_effect:.4f}")
    
    # Top biomarkers by different metrics
    print(f"\nTop 10 Biomarkers by Absolute Effect Size:")
    print("Biomarker\t\t\tMean Effect\tImpact Score\tDirection\tConsistency")
    print("-" * 85)
    
    # Sort by absolute effect size for this display
    sorted_by_effect = sorted(biomarker_data, key=lambda x: x['Abs_Mean_Effect_Size'], reverse=True)
    for i, biomarker in enumerate(sorted_by_effect[:10]):
        name_short = biomarker['Biomarker'].replace('g__', '')[:20]
        print(f"{name_short:20s}\t{biomarker['Mean_Effect_Size']:8.4f}\t{biomarker['Impact_Score']:8.1f}\t{biomarker['Direction_Symbol']:1s}\t{biomarker['Weighted_Consistency']:7.3f}")
    
    print(f"\nTop 10 Biomarkers by Absolute Impact Score:")
    print("Biomarker\t\t\tImpact Score\tMean Effect\tDirection\tConsistency")
    print("-" * 85)
    for i, biomarker in enumerate(biomarker_data[:10]):  # Already sorted by impact score
        name_short = biomarker['Biomarker'].replace('g__', '')[:20]
        print(f"{name_short:20s}\t{biomarker['Impact_Score']:8.1f}\t{biomarker['Mean_Effect_Size']:8.4f}\t{biomarker['Direction_Symbol']:1s}\t{biomarker['Weighted_Consistency']:7.3f}")
    
    # Consistency statistics
    high_consistency = sum(1 for b in biomarker_data if b['Weighted_Consistency'] >= 0.8)
    moderate_consistency = sum(1 for b in biomarker_data if 0.6 <= b['Weighted_Consistency'] < 0.8)
    print(f"\nConsistency Distribution:")
    print(f"High consistency (≥80%): {high_consistency} biomarkers")
    print(f"Moderate consistency (60-80%): {moderate_consistency} biomarkers")
    print(f"Lower consistency (<60%): {len(biomarker_data) - high_consistency - moderate_consistency} biomarkers")

def main():
    """Generate enhanced high-performer biomarker TSV with Effect Size and Impact Score details"""
    print("=== ENHANCED HIGH-PERFORMER BIOMARKER TSV GENERATOR ===")
    print("Creating comprehensive biomarker analysis with Effect Size and Impact Score details")
    print()
    
    # Load high-performer data
    X, y, studies, feature_names = load_high_performer_data()
    
    # Calculate enhanced biomarker scores
    biomarker_data = calculate_enhanced_biomarker_scores(X, y, studies, feature_names)
    
    # Create enhanced TSV file
    output_file = "high_performer_enhanced_biomarker_scores.tsv"
    create_enhanced_biomarker_tsv(biomarker_data, output_file)
    
    print(f"\n=== ENHANCED TSV GENERATION COMPLETED ===")
    print(f"✓ Enhanced high-performer biomarker analysis completed")
    print(f"✓ TSV file created: {output_file}")
    print(f"✓ Includes both Effect Size and Impact Score with detailed statistics")
    print(f"✓ Individual study effect sizes and impacts included")
    print(f"✓ Ready for detailed biomarker analysis and interpretation")

if __name__ == "__main__":
    main()