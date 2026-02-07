#!/usr/bin/env python3
"""
High-Performer Biomarker Impact Score TSV Generator
===================================================

Generates comprehensive biomarker Impact Score TSV file for high-performer subset analysis.
Includes Impact Score, Weighted Consistency, Direction, and Study Coverage.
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
    print("Loading high-performer subset data for biomarker analysis...")
    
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

def calculate_comprehensive_biomarker_scores(X, y, studies, feature_names):
    """Calculate comprehensive biomarker scores for high-performer studies"""
    print("Calculating comprehensive biomarker Impact Scores...")
    
    biomarker_data = []
    unique_studies = np.unique(studies)
    
    print(f"Analyzing {len(feature_names)} biomarkers across {len(unique_studies)} high-performer studies")
    
    for feat_idx, feature_name in enumerate(feature_names):
        study_effects = []
        study_impacts = []
        study_sample_sizes = []
        contributing_studies = []
        study_directions = []
        
        total_weighted_impact = 0.0
        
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
                    
                    # Weight by sample size for overall impact
                    weighted_impact = study_impact
                    total_weighted_impact += weighted_impact
                    
                    study_effects.append(effect_size)
                    study_impacts.append(study_impact)
                    study_sample_sizes.append(n1 + n2)
                    contributing_studies.append(study)
                    study_directions.append(1 if effect_size > 0 else -1)
                    
                except:
                    continue
        
        # Only include biomarkers present in at least 3 studies
        if len(contributing_studies) >= 3:
            # Calculate weighted consistency
            if study_effects:
                # Weight by sample size for consistency calculation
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
                else:
                    overall_direction = "Decreased"
                
                # Statistics
                mean_effect = np.mean(study_effects)
                abs_mean_effect = abs(mean_effect)
                total_samples = sum(study_sample_sizes)
                
                biomarker_data.append({
                    'Biomarker': feature_name,
                    'Impact_Score': total_weighted_impact,
                    'Direction': overall_direction,
                    'N_Studies': len(contributing_studies),
                    'Weighted_Consistency': weighted_consistency,
                    'Simple_Consistency': simple_consistency,
                    'Mean_Effect_Size': mean_effect,
                    'Abs_Mean_Effect_Size': abs_mean_effect,
                    'Total_Samples': total_samples,
                    'Studies_List': ','.join(contributing_studies)
                })
    
    print(f"Calculated comprehensive scores for {len(biomarker_data)} qualifying biomarkers")
    return biomarker_data

def create_biomarker_tsv(biomarker_data, output_file):
    """Create comprehensive biomarker TSV file"""
    print(f"Creating biomarker TSV file: {output_file}")
    
    # Sort by absolute Impact Score
    biomarker_data.sort(key=lambda x: abs(x['Impact_Score']), reverse=True)
    
    # Write to TSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = [
            'Biomarker', 'Impact_Score', 'Direction', 'N_Studies', 
            'Weighted_Consistency', 'Simple_Consistency', 'Mean_Effect_Size',
            'Abs_Mean_Effect_Size', 'Total_Samples', 'Studies_List'
        ]
        
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()
        
        for biomarker in biomarker_data:
            # Format numerical values
            formatted_biomarker = {
                'Biomarker': biomarker['Biomarker'],
                'Impact_Score': f"{biomarker['Impact_Score']:.2f}",
                'Direction': biomarker['Direction'],
                'N_Studies': biomarker['N_Studies'],
                'Weighted_Consistency': f"{biomarker['Weighted_Consistency']:.4f}",
                'Simple_Consistency': f"{biomarker['Simple_Consistency']:.4f}",
                'Mean_Effect_Size': f"{biomarker['Mean_Effect_Size']:.4f}",
                'Abs_Mean_Effect_Size': f"{biomarker['Abs_Mean_Effect_Size']:.4f}",
                'Total_Samples': biomarker['Total_Samples'],
                'Studies_List': biomarker['Studies_List']
            }
            writer.writerow(formatted_biomarker)
    
    print(f"Successfully created {output_file} with {len(biomarker_data)} biomarkers")
    
    # Summary statistics
    print(f"\nBiomarker Summary Statistics:")
    print(f"Total qualifying biomarkers: {len(biomarker_data)}")
    
    decreased_count = sum(1 for b in biomarker_data if b['Direction'] == 'Decreased')
    increased_count = sum(1 for b in biomarker_data if b['Direction'] == 'Increased')
    print(f"Decreased in PD: {decreased_count} ({decreased_count/len(biomarker_data)*100:.1f}%)")
    print(f"Increased in PD: {increased_count} ({increased_count/len(biomarker_data)*100:.1f}%)")
    
    # Top biomarkers
    print(f"\nTop 10 Biomarkers by Absolute Impact Score:")
    print("Biomarker\t\t\tImpact Score\tDirection\tConsistency")
    print("-" * 70)
    for i, biomarker in enumerate(biomarker_data[:10]):
        name_short = biomarker['Biomarker'].replace('g__', '')[:20]
        print(f"{name_short:20s}\t{biomarker['Impact_Score']:8.1f}\t{biomarker['Direction']:9s}\t{biomarker['Weighted_Consistency']:7.3f}")
    
    # Consistency statistics
    high_consistency = sum(1 for b in biomarker_data if b['Weighted_Consistency'] >= 0.8)
    moderate_consistency = sum(1 for b in biomarker_data if 0.6 <= b['Weighted_Consistency'] < 0.8)
    print(f"\nConsistency Distribution:")
    print(f"High consistency (≥80%): {high_consistency} biomarkers")
    print(f"Moderate consistency (60-80%): {moderate_consistency} biomarkers")
    print(f"Lower consistency (<60%): {len(biomarker_data) - high_consistency - moderate_consistency} biomarkers")

def main():
    """Generate high-performer biomarker Impact Score TSV"""
    print("=== HIGH-PERFORMER BIOMARKER TSV GENERATOR ===")
    print("Creating comprehensive biomarker Impact Scores for high-performer subset")
    print()
    
    # Load high-performer data
    X, y, studies, feature_names = load_high_performer_data()
    
    # Calculate comprehensive biomarker scores
    biomarker_data = calculate_comprehensive_biomarker_scores(X, y, studies, feature_names)
    
    # Create TSV file
    output_file = "high_performer_biomarker_impact_scores.tsv"
    create_biomarker_tsv(biomarker_data, output_file)
    
    print(f"\n=== TSV GENERATION COMPLETED ===")
    print(f"✓ High-performer biomarker analysis completed")
    print(f"✓ TSV file created: {output_file}")
    print(f"✓ Ready for visualization and further analysis")

if __name__ == "__main__":
    main()