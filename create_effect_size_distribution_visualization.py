#!/usr/bin/env python3
"""
Effect Size Distribution Visualization
=====================================

Creates comprehensive visualizations of effect size distributions across all 17 studies
in the Romano dataset. Shows distribution patterns, study-specific effects, and 
biomarker-level effect size analysis.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import pandas as pd
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")

def load_comprehensive_data():
    """Load data from all 17 studies for effect size analysis"""
    print("Loading comprehensive dataset (all 17 studies) for effect size analysis...")
    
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
    
    # Prepare arrays for all studies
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
    
    print(f"Comprehensive data loaded:")
    print(f"Total samples: {len(X)}")
    print(f"Total features: {len(feature_names)}")
    print(f"Studies: {len(np.unique(studies))}")
    print(f"PD cases: {np.sum(y == 1)} ({np.sum(y == 1)/len(y)*100:.1f}%)")
    print(f"HC controls: {np.sum(y == 0)} ({np.sum(y == 0)/len(y)*100:.1f}%)")
    print()
    
    return X, y, studies, feature_names

def calculate_comprehensive_effect_sizes(X, y, studies, feature_names):
    """Calculate effect sizes for all biomarker-study combinations"""
    print("Calculating comprehensive effect sizes across all studies...")
    
    effect_size_data = []
    unique_studies = np.unique(studies)
    
    print(f"Analyzing {len(feature_names)} biomarkers across {len(unique_studies)} studies")
    
    # Track progress
    processed_combinations = 0
    total_combinations = len(feature_names) * len(unique_studies)
    
    for feat_idx, feature_name in enumerate(feature_names):
        if feat_idx % 100 == 0:
            print(f"Processing feature {feat_idx}/{len(feature_names)} ({feat_idx/len(feature_names)*100:.1f}%)")
        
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
                    
                    # Impact score
                    impact_score = effect_size * (n1 + n2)
                    
                    effect_size_data.append({
                        'Biomarker': feature_name,
                        'Study': study,
                        'Effect_Size': effect_size,
                        'Abs_Effect_Size': abs(effect_size),
                        'Impact_Score': impact_score,
                        'P_Value': p_value,
                        'N_PD': n1,
                        'N_HC': n2,
                        'N_Total': n1 + n2,
                        'Direction': 'Increased' if effect_size > 0 else 'Decreased'
                    })
                    
                except:
                    continue
            
            processed_combinations += 1
    
    print(f"Calculated effect sizes for {len(effect_size_data)} biomarker-study combinations")
    return effect_size_data

def create_effect_size_distribution_plots(effect_size_data):
    """Create comprehensive effect size distribution visualizations"""
    
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame(effect_size_data)
    
    # Create comprehensive figure
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1], width_ratios=[1, 1, 1])
    
    # Main title
    fig.suptitle('Effect Size Distribution Analysis - Comprehensive 17-Study Dataset', 
                 fontsize=20, fontweight='bold', y=0.95)
    
    # 1. Overall effect size distribution (top left)
    ax1 = fig.add_subplot(gs[0, 0])
    effect_sizes = df['Effect_Size'].values
    ax1.hist(effect_sizes, bins=100, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='No Effect')
    ax1.axvline(x=np.mean(effect_sizes), color='green', linestyle='-', linewidth=2, 
                label=f'Mean: {np.mean(effect_sizes):.4f}')
    ax1.set_xlabel('Effect Size', fontweight='bold')
    ax1.set_ylabel('Frequency', fontweight='bold')
    ax1.set_title('Overall Effect Size Distribution\n(All Biomarker-Study Combinations)', fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Add statistics text
    stats_text = f'Total: {len(effect_sizes):,} combinations\\nMean: {np.mean(effect_sizes):.4f}\\nStd: {np.std(effect_sizes):.4f}\\nMedian: {np.median(effect_sizes):.4f}'
    ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, fontsize=9,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 2. Absolute effect size distribution (top middle)
    ax2 = fig.add_subplot(gs[0, 1])
    abs_effect_sizes = df['Abs_Effect_Size'].values
    ax2.hist(abs_effect_sizes, bins=100, alpha=0.7, color='lightcoral', edgecolor='black')
    ax2.axvline(x=np.mean(abs_effect_sizes), color='darkred', linestyle='-', linewidth=2,
                label=f'Mean: {np.mean(abs_effect_sizes):.4f}')
    ax2.set_xlabel('Absolute Effect Size', fontweight='bold')
    ax2.set_ylabel('Frequency', fontweight='bold')
    ax2.set_title('Absolute Effect Size Distribution\\n(Magnitude Only)', fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # Effect size categories
    small_effects = np.sum(abs_effect_sizes < 0.1)
    medium_effects = np.sum((abs_effect_sizes >= 0.1) & (abs_effect_sizes < 0.3))
    large_effects = np.sum(abs_effect_sizes >= 0.3)
    
    stats_text2 = f'Small (<0.1): {small_effects:,} ({small_effects/len(abs_effect_sizes)*100:.1f}%)\\nMedium (0.1-0.3): {medium_effects:,} ({medium_effects/len(abs_effect_sizes)*100:.1f}%)\\nLarge (≥0.3): {large_effects:,} ({large_effects/len(abs_effect_sizes)*100:.1f}%)'
    ax2.text(0.98, 0.98, stats_text2, transform=ax2.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # 3. Study-specific effect size patterns (top right)
    ax3 = fig.add_subplot(gs[0, 2])
    study_means = df.groupby('Study')['Abs_Effect_Size'].mean().sort_values(ascending=False)
    studies_list = study_means.index.tolist()
    means_list = study_means.values.tolist()
    
    colors = ['darkgreen' if x >= 0.02 else 'orange' if x >= 0.015 else 'red' for x in means_list]
    bars = ax3.bar(range(len(studies_list)), means_list, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Study', fontweight='bold')
    ax3.set_ylabel('Mean Absolute Effect Size', fontweight='bold')
    ax3.set_title('Study-Specific Mean Effect Sizes\\n(Ranked by Magnitude)', fontweight='bold')
    ax3.set_xticks(range(len(studies_list)))
    ax3.set_xticklabels(studies_list, rotation=45, ha='right')
    ax3.grid(axis='y', alpha=0.3)
    
    # Add overall mean line
    overall_mean = np.mean(abs_effect_sizes)
    ax3.axhline(y=overall_mean, color='blue', linestyle='--', linewidth=2, 
                label=f'Overall Mean: {overall_mean:.4f}')
    ax3.legend()
    
    # 4. Effect size vs sample size (second row left)
    ax4 = fig.add_subplot(gs[1, 0])
    sample_sizes = df['N_Total'].values
    scatter = ax4.scatter(sample_sizes, abs_effect_sizes, alpha=0.3, s=1)
    ax4.set_xlabel('Sample Size (N_Total)', fontweight='bold')
    ax4.set_ylabel('Absolute Effect Size', fontweight='bold')
    ax4.set_title('Effect Size vs Sample Size\\n(Power Analysis)', fontweight='bold')
    ax4.grid(alpha=0.3)
    
    # Add trend line
    z = np.polyfit(sample_sizes, abs_effect_sizes, 1)
    p = np.poly1d(z)
    ax4.plot(sample_sizes, p(sample_sizes), "r--", alpha=0.8, linewidth=2)
    
    # Correlation
    correlation = np.corrcoef(sample_sizes, abs_effect_sizes)[0, 1]
    ax4.text(0.02, 0.98, f'Correlation: {correlation:.3f}', transform=ax4.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
    
    # 5. Direction bias analysis (second row middle)
    ax5 = fig.add_subplot(gs[1, 1])
    direction_counts = df['Direction'].value_counts()
    colors_pie = ['lightcoral', 'lightblue']
    wedges, texts, autotexts = ax5.pie(direction_counts.values, labels=direction_counts.index, 
                                      autopct='%1.1f%%', colors=colors_pie, startangle=90)
    ax5.set_title('Direction Bias in Effect Sizes\\n(Increased vs Decreased in PD)', fontweight='bold')
    
    # Make percentage text bold
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(12)
    
    # 6. Top biomarkers by effect size variability (second row right)
    ax6 = fig.add_subplot(gs[1, 2])
    biomarker_std = df.groupby('Biomarker')['Effect_Size'].std().sort_values(ascending=False)
    top_variable_biomarkers = biomarker_std.head(15)
    
    biomarker_names = [name.replace('g__', '') for name in top_variable_biomarkers.index]
    ax6.barh(range(len(biomarker_names)), top_variable_biomarkers.values, 
             color='purple', alpha=0.7, edgecolor='black')
    ax6.set_ylabel('Biomarker', fontweight='bold')
    ax6.set_xlabel('Effect Size Standard Deviation', fontweight='bold')
    ax6.set_title('Most Variable Biomarkers\\n(Highest Cross-Study Effect Size Variation)', fontweight='bold')
    ax6.set_yticks(range(len(biomarker_names)))
    ax6.set_yticklabels(biomarker_names, fontsize=9)
    ax6.grid(axis='x', alpha=0.3)
    
    # 7. P-value vs effect size (third row left)
    ax7 = fig.add_subplot(gs[2, 0])
    p_values = df['P_Value'].values
    # Log transform p-values for better visualization
    log_p_values = -np.log10(p_values + 1e-300)  # Add small constant to avoid log(0)
    
    scatter = ax7.scatter(abs_effect_sizes, log_p_values, alpha=0.3, s=1, c=sample_sizes, 
                         cmap='viridis')
    ax7.set_xlabel('Absolute Effect Size', fontweight='bold')
    ax7.set_ylabel('-log10(P-value)', fontweight='bold')
    ax7.set_title('Statistical Significance vs Effect Size\\n(Colored by Sample Size)', fontweight='bold')
    ax7.grid(alpha=0.3)
    
    # Add significance thresholds
    ax7.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p=0.05')
    ax7.axhline(y=-np.log10(0.001), color='orange', linestyle='--', alpha=0.7, label='p=0.001')
    ax7.legend()
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax7)
    cbar.set_label('Sample Size', fontweight='bold')
    
    # 8. Impact score distribution (third row middle)
    ax8 = fig.add_subplot(gs[2, 1])
    impact_scores = df['Impact_Score'].values
    ax8.hist(impact_scores, bins=100, alpha=0.7, color='gold', edgecolor='black')
    ax8.axvline(x=0, color='red', linestyle='--', linewidth=2, label='No Impact')
    ax8.axvline(x=np.mean(impact_scores), color='purple', linestyle='-', linewidth=2,
                label=f'Mean: {np.mean(impact_scores):.1f}')
    ax8.set_xlabel('Impact Score (Effect Size × Sample Size)', fontweight='bold')
    ax8.set_ylabel('Frequency', fontweight='bold')
    ax8.set_title('Impact Score Distribution\\n(Combined Effect & Statistical Power)', fontweight='bold')
    ax8.legend()
    ax8.grid(alpha=0.3)
    
    # 9. Effect size by study quality (third row right)
    ax9 = fig.add_subplot(gs[2, 2])
    
    # Calculate study quality metrics (mean sample size as proxy)
    study_quality = df.groupby('Study')['N_Total'].mean().sort_values(ascending=False)
    study_effect_means = df.groupby('Study')['Abs_Effect_Size'].mean()
    
    # Align data
    quality_scores = []
    effect_means = []
    study_names = []
    
    for study in study_quality.index:
        if study in study_effect_means.index:
            quality_scores.append(study_quality[study])
            effect_means.append(study_effect_means[study])
            study_names.append(study)
    
    scatter = ax9.scatter(quality_scores, effect_means, s=100, alpha=0.7, 
                         c=range(len(study_names)), cmap='tab20')
    
    # Add study labels
    for i, study in enumerate(study_names):
        ax9.annotate(study, (quality_scores[i], effect_means[i]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    ax9.set_xlabel('Study Quality (Mean Sample Size)', fontweight='bold')
    ax9.set_ylabel('Mean Absolute Effect Size', fontweight='bold')  
    ax9.set_title('Study Quality vs Effect Size\\n(Sample Size as Quality Proxy)', fontweight='bold')
    ax9.grid(alpha=0.3)
    
    # Add correlation
    correlation = np.corrcoef(quality_scores, effect_means)[0, 1]
    ax9.text(0.02, 0.98, f'Correlation: {correlation:.3f}', transform=ax9.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    # 10. Summary statistics table (bottom row)
    ax10 = fig.add_subplot(gs[3, :])
    ax10.axis('off')
    
    # Create summary statistics table
    summary_stats = [
        ['Metric', 'Value', 'Interpretation'],
        ['Total Biomarker-Study Combinations', f'{len(effect_size_data):,}', 'Complete analysis coverage'],
        ['Mean Effect Size', f'{np.mean(effect_sizes):.4f}', 'Slight overall increase in PD'],
        ['Mean Absolute Effect Size', f'{np.mean(abs_effect_sizes):.4f}', 'Small-medium average magnitude'],
        ['Median Absolute Effect Size', f'{np.median(abs_effect_sizes):.4f}', 'Typical effect magnitude'],
        ['Large Effects (|ES| ≥ 0.3)', f'{large_effects:,} ({large_effects/len(abs_effect_sizes)*100:.1f}%)', 'Substantial biological differences'],
        ['Effect Size Range', f'{np.min(effect_sizes):.3f} to {np.max(effect_sizes):.3f}', 'Full spectrum of effects'],
        ['Most Variable Biomarker', f'{biomarker_std.index[0].replace("g__", "")}', f'StdDev: {biomarker_std.iloc[0]:.3f}'],
        ['Highest Mean Effect Study', f'{study_means.index[0]}', f'Mean |ES|: {study_means.iloc[0]:.4f}'],
        ['Sample Size-Effect Correlation', f'{correlation:.3f}', 'Relationship between power and effect'],
    ]
    
    table = ax10.table(cellText=summary_stats[1:], colLabels=summary_stats[0],
                      cellLoc='left', loc='center', bbox=[0.1, 0.1, 0.8, 0.8])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style the table
    for i in range(len(summary_stats)):
        for j in range(3):
            if i == 0:  # Header row
                table[(i, j)].set_facecolor('#4CAF50')
                table[(i, j)].set_text_props(weight='bold', color='white')
            else:
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f2f2f2')
                else:
                    table[(i, j)].set_facecolor('white')
    
    ax10.set_title('Comprehensive Effect Size Analysis Summary', 
                   fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('comprehensive_effect_size_distribution_analysis.png', dpi=300, bbox_inches='tight')
    print("Created: comprehensive_effect_size_distribution_analysis.png")

def main():
    """Generate comprehensive effect size distribution analysis"""
    print("=== COMPREHENSIVE EFFECT SIZE DISTRIBUTION ANALYSIS ===")
    print("Analyzing effect size patterns across all 17 studies in Romano dataset\\n")
    
    # Load comprehensive data
    X, y, studies, feature_names = load_comprehensive_data()
    
    # Calculate effect sizes for all combinations
    effect_size_data = calculate_comprehensive_effect_sizes(X, y, studies, feature_names)
    
    # Create comprehensive visualizations
    create_effect_size_distribution_plots(effect_size_data)
    
    print(f"\\n=== EFFECT SIZE ANALYSIS COMPLETED ===")
    print("✓ Comprehensive effect size analysis completed")
    print("✓ All 17 studies analyzed")
    print(f"✓ {len(effect_size_data):,} biomarker-study combinations processed")
    print("✓ Multi-panel visualization created")
    print("✓ Statistical patterns and distributions mapped")

if __name__ == "__main__":
    main()