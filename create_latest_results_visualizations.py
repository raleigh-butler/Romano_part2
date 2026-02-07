#!/usr/bin/env python3
"""
Create Visualizations for Latest Results
=======================================

Creates comprehensive visualizations for:
1. Dual Methodology Comparison (LOSO vs Stratified)
2. RFE Feature Selection Performance
3. Top Biomarker Impact Scores
4. Performance Evolution Timeline
5. Study-Specific Performance Analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")

def create_performance_evolution_plot():
    """Create timeline of performance improvements"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Performance evolution data
    methods = [
        'Random Forest Baseline',
        'Stratified Clean\nMethodology', 
        'RFE Optimized\n(Final)'
    ]
    
    loso_performance = [60.9, 65.5, np.nan]  # LOSO not applicable to stratified
    stratified_performance = [np.nan, 65.5, 67.4]
    
    # Create dual bars
    x = np.arange(len(methods))
    width = 0.35
    
    # Plot bars
    bars1 = ax.bar(x - width/2, [60.9, np.nan, 60.5], width, 
                   label='Cross-Study (LOSO)', color='#FF6B6B', alpha=0.8)
    bars2 = ax.bar(x + width/2, [np.nan, 65.5, 67.4], width,
                   label='Within-Dataset (Stratified)', color='#4ECDC4', alpha=0.8)
    
    # Annotations
    ax.annotate('60.9%', (x[0] - width/2, 60.9), ha='center', va='bottom', fontweight='bold')
    ax.annotate('65.5%', (x[1] + width/2, 65.5), ha='center', va='bottom', fontweight='bold')
    ax.annotate('60.5%', (x[2] - width/2, 60.5), ha='center', va='bottom', fontweight='bold')
    ax.annotate('67.4%\n(NEW CEILING)', (x[2] + width/2, 67.4), ha='center', va='bottom', 
                fontweight='bold', fontsize=12, color='darkgreen')
    
    # Improvement arrows
    ax.annotate('', xy=(x[2] + width/2, 67.4), xytext=(x[1] + width/2, 65.5),
                arrowprops=dict(arrowstyle='->', color='green', lw=2))
    ax.text(x[2] + width/2 - 0.1, 66.5, '+1.9%', color='green', fontweight='bold')
    
    ax.set_ylabel('AUC Performance (%)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Methodology Evolution', fontsize=12, fontweight='bold')
    ax.set_title('Performance Evolution: Cross-Study vs Within-Dataset Classification', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(50, 70)
    
    plt.tight_layout()
    plt.savefig('performance_evolution.png', dpi=300, bbox_inches='tight')
    print("Created: performance_evolution.png")

def create_dual_methodology_comparison():
    """Compare LOSO vs Stratified methodologies"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Left plot: Performance comparison
    methods = ['LOSO\n(Cross-Study)', 'Stratified\n(Within-Dataset)']
    performance = [60.5, 67.4]
    std_devs = [11.2, 1.4]
    colors = ['#FF6B6B', '#4ECDC4']
    
    bars = ax1.bar(methods, performance, yerr=std_devs, capsize=10, 
                   color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for bar, perf, std in zip(bars, performance, std_devs):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + std + 0.5,
                f'{perf:.1f}% ± {std:.1f}%', ha='center', va='bottom', 
                fontweight='bold', fontsize=12)
    
    ax1.set_ylabel('AUC Performance (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Methodology Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 85)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add interpretation box
    ax1.text(0.5, 25, '6.9-point gap indicates\nstudy heterogeneity\nis the major barrier', 
             ha='center', va='center', bbox=dict(boxstyle="round,pad=0.3", 
             facecolor='lightyellow', alpha=0.8), fontsize=10)
    
    # Right plot: Variance comparison
    ax2.bar(methods, std_devs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Standard Deviation (AUC %)', fontsize=12, fontweight='bold')
    ax2.set_title('Performance Variance', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, std in enumerate(std_devs):
        ax2.text(i, std + 0.2, f'{std:.1f}%', ha='center', va='bottom', 
                fontweight='bold', fontsize=12)
    
    # Add interpretation
    ax2.text(0.5, 6, '8x lower variance in\nstratified confirms\nstudy effects dominate', 
             ha='center', va='center', bbox=dict(boxstyle="round,pad=0.3", 
             facecolor='lightblue', alpha=0.8), fontsize=10)
    
    plt.tight_layout()
    plt.savefig('dual_methodology_comparison.png', dpi=300, bbox_inches='tight')
    print("Created: dual_methodology_comparison.png")

def create_feature_selection_comparison():
    """Compare different feature selection methods"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Feature selection results
    methods = [
        'RFE\n(Winner)',
        'Baseline\nImpact Score',
        'Impact ×\nConsistency',
        'Multi-Criteria',
        'LASSO',
        'Mutual Info',
        'Functional\nGroups'
    ]
    
    performance = [67.4, 66.1, 65.0, 64.9, 63.9, 63.0, 59.5]
    std_devs = [1.4, 2.5, 2.5, 2.9, 1.2, 1.3, 0.8]
    
    # Color coding: green for improvements, red for decreases
    colors = ['darkgreen' if p >= 66.1 else 'red' if p < 60 else 'orange' for p in performance]
    
    bars = ax.bar(methods, performance, yerr=std_devs, capsize=5,
                  color=colors, alpha=0.7, edgecolor='black', linewidth=1)
    
    # Add value labels
    for bar, perf, std in zip(bars, performance, std_devs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.2,
                f'{perf:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Add improvement annotation
    ax.annotate('NEW CEILING\n+1.3 points', xy=(0, 67.4), xytext=(0.5, 69),
                arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2),
                fontweight='bold', color='darkgreen', ha='center')
    
    ax.set_ylabel('AUC Performance (%)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Feature Selection Method', fontsize=12, fontweight='bold')
    ax.set_title('Advanced Feature Selection Comparison\n(Stratified 85%/15% Validation)', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(58, 70)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('feature_selection_comparison.png', dpi=300, bbox_inches='tight')
    print("Created: feature_selection_comparison.png")

def create_top_biomarkers_visualization():
    """Visualize top biomarkers with Impact Scores"""
    # Load biomarker data
    try:
        df = pd.read_csv('biomarker_impact_scores.tsv', sep='\t')
        
        # Get top 15 biomarkers by absolute impact score
        df['Abs_Impact'] = df['Impact_Score'].abs()
        top_biomarkers = df.nlargest(15, 'Abs_Impact')
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Left plot: Top biomarkers by Impact Score
        biomarker_names = [name.replace('g__', '') for name in top_biomarkers['Biomarker']]
        impact_scores = top_biomarkers['Impact_Score'].values
        colors = ['red' if x < 0 else 'blue' for x in impact_scores]
        
        bars = ax1.barh(biomarker_names, impact_scores, color=colors, alpha=0.7, edgecolor='black')
        
        # Add value labels
        for bar, score in zip(bars, impact_scores):
            width = bar.get_width()
            ax1.text(width + (10 if width > 0 else -10), bar.get_y() + bar.get_height()/2,
                    f'{score:.0f}', ha='left' if width > 0 else 'right', va='center', 
                    fontweight='bold', fontsize=9)
        
        ax1.set_xlabel('Impact Score', fontsize=12, fontweight='bold')
        ax1.set_title('Top 15 Biomarkers by Impact Score\n(Red = Decreased in PD, Blue = Increased in PD)', 
                      fontsize=12, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        ax1.axvline(x=0, color='black', linestyle='-', alpha=0.8)
        
        # Right plot: Weighted Consistency
        consistency_scores = top_biomarkers['Weighted_Consistency'].values * 100
        bars2 = ax2.barh(biomarker_names, consistency_scores, color='green', alpha=0.7, edgecolor='black')
        
        # Add value labels
        for bar, consistency in zip(bars2, consistency_scores):
            width = bar.get_width()
            ax2.text(width + 1, bar.get_y() + bar.get_height()/2,
                    f'{consistency:.1f}%', ha='left', va='center', 
                    fontweight='bold', fontsize=9)
        
        ax2.set_xlabel('Weighted Consistency (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Cross-Study Consistency\n(% Agreement Across Studies)', 
                      fontsize=12, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        ax2.set_xlim(0, 100)
        
        plt.tight_layout()
        plt.savefig('top_biomarkers_visualization.png', dpi=300, bbox_inches='tight')
        print("Created: top_biomarkers_visualization.png")
        
    except FileNotFoundError:
        print("Warning: biomarker_impact_scores.tsv not found - skipping biomarker visualization")

def create_study_performance_heatmap():
    """Create study-specific performance visualization"""
    # Study performance data from our LOSO results
    studies = ['Aho', 'Cirstea', 'Heintz_Bushart', 'Hopfner', 'Jo', 'Kenna', 
               'Keshavarzian', 'Lubomski', 'Nishiwaki', 'Petrov', 'Pietrucci', 
               'Qian', 'Tan', 'Wallen151', 'Wallen251', 'Weis', 'Zhang']
    
    performance = [71.1, 54.9, 55.2, 39.4, 72.2, 57.8, 67.7, 44.5, 65.9, 
                   71.4, 48.9, 60.0, 68.7, 54.4, 45.8, 70.1, 79.9]
    
    sample_sizes = [131, 300, 64, 55, 172, 133, 65, 184, 360, 161, 152, 90, 
                    200, 326, 507, 64, 200]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Top plot: Performance by study
    colors = ['darkgreen' if p >= 70 else 'orange' if p >= 60 else 'red' for p in performance]
    bars = ax1.bar(studies, performance, color=colors, alpha=0.8, edgecolor='black')
    
    # Add value labels
    for bar, perf in zip(bars, performance):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{perf:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    ax1.axhline(y=60.5, color='blue', linestyle='--', linewidth=2, alpha=0.7, label='Mean LOSO (60.5%)')
    ax1.set_ylabel('LOSO AUC Performance (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Individual Study Performance (LOSO Cross-Validation)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(30, 85)
    
    # Bottom plot: Sample sizes
    ax2.bar(studies, sample_sizes, color='steelblue', alpha=0.8, edgecolor='black')
    ax2.set_ylabel('Sample Size', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Study', fontsize=12, fontweight='bold')
    ax2.set_title('Study Sample Sizes', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # Rotate x-axis labels
    for ax in [ax1, ax2]:
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('study_performance_analysis.png', dpi=300, bbox_inches='tight')
    print("Created: study_performance_analysis.png")

def create_methodology_summary_infographic():
    """Create comprehensive summary infographic"""
    fig = plt.figure(figsize=(16, 12))
    
    # Create custom layout
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 0.5], width_ratios=[1, 1, 1, 1])
    
    # Title
    fig.suptitle('Parkinson\'s Disease Microbiome Analysis - Comprehensive Results', 
                 fontsize=20, fontweight='bold', y=0.95)
    
    # Top row: Key metrics
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.text(0.5, 0.5, '60.5%\nLOSO AUC\n(Cross-Study)', ha='center', va='center', 
             fontsize=16, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", 
             facecolor='#FF6B6B', alpha=0.8))
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    ax1.set_title('External Validity', fontweight='bold')
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.text(0.5, 0.5, '67.4%\nRFE AUC\n(Within-Dataset)', ha='center', va='center', 
             fontsize=16, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", 
             facecolor='#4ECDC4', alpha=0.8))
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    ax2.set_title('Internal Validity', fontweight='bold')
    
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.text(0.5, 0.5, '678\nQualifying\nBiomarkers', ha='center', va='center', 
             fontsize=16, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", 
             facecolor='#95E1D3', alpha=0.8))
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis('off')
    ax3.set_title('Feature Pool', fontweight='bold')
    
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.text(0.5, 0.5, '3,164\nSamples\n17 Studies', ha='center', va='center', 
             fontsize=16, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", 
             facecolor='#F38BA8', alpha=0.8))
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')
    ax4.set_title('Dataset Scale', fontweight='bold')
    
    # Middle: Top biomarkers (if available)
    ax5 = fig.add_subplot(gs[1:3, :2])
    try:
        df = pd.read_csv('biomarker_impact_scores.tsv', sep='\t')
        df['Abs_Impact'] = df['Impact_Score'].abs()
        top_5 = df.nlargest(5, 'Abs_Impact')
        
        biomarkers = [name.replace('g__', '') for name in top_5['Biomarker']]
        scores = top_5['Impact_Score'].values
        colors = ['red' if x < 0 else 'blue' for x in scores]
        
        bars = ax5.barh(biomarkers, scores, color=colors, alpha=0.7)
        ax5.set_xlabel('Impact Score', fontweight='bold')
        ax5.set_title('Top 5 Biomarkers by Impact Score', fontweight='bold', fontsize=14)
        ax5.grid(axis='x', alpha=0.3)
        ax5.axvline(x=0, color='black', linestyle='-', alpha=0.8)
        
    except FileNotFoundError:
        ax5.text(0.5, 0.5, 'Top Biomarkers:\n\n• Ruthenibacterium ↓\n• Alistipes ↓\n• Akkermansia ↓\n• Parabacteroides ↓\n• Bifidobacterium ↓', 
                 ha='center', va='center', fontsize=12, 
                 bbox=dict(boxstyle="round,pad=0.5", facecolor='lightyellow', alpha=0.8))
        ax5.set_xlim(0, 1)
        ax5.set_ylim(0, 1)
        ax5.axis('off')
        ax5.set_title('Top 5 Biomarkers (Decreased in PD)', fontweight='bold', fontsize=14)
    
    # Right middle: Performance evolution
    ax6 = fig.add_subplot(gs[1:3, 2:])
    methods = ['Baseline\nRF', 'Stratified\nClean', 'RFE\nOptimized']
    loso_perf = [60.9, np.nan, 60.5]
    strat_perf = [np.nan, 65.5, 67.4]
    
    x = np.arange(len(methods))
    width = 0.35
    ax6.bar(x - width/2, loso_perf, width, label='LOSO', color='#FF6B6B', alpha=0.8)
    ax6.bar(x + width/2, strat_perf, width, label='Stratified', color='#4ECDC4', alpha=0.8)
    
    ax6.set_ylabel('AUC Performance (%)', fontweight='bold')
    ax6.set_title('Performance Evolution', fontweight='bold', fontsize=14)
    ax6.set_xticks(x)
    ax6.set_xticklabels(methods)
    ax6.legend()
    ax6.grid(axis='y', alpha=0.3)
    ax6.set_ylim(50, 70)
    
    # Bottom: Key insights
    ax7 = fig.add_subplot(gs[3, :])
    insights_text = ("Key Insights: • RFE optimization achieved +1.3 AUC improvement through synergistic biomarker selection  "
                    "• 6.9-point gap between methods confirms study heterogeneity is primary barrier  "
                    "• Cross-study consistency (74-86%) validates genuine biological signals  "
                    "• Therapeutic targets: Akkermansia (FDA-approved), SCFA pathways, gut barrier repair")
    
    ax7.text(0.5, 0.5, insights_text, ha='center', va='center', fontsize=11, 
             bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.3),
             wrap=True)
    ax7.set_xlim(0, 1)
    ax7.set_ylim(0, 1)
    ax7.axis('off')
    
    plt.tight_layout()
    plt.savefig('methodology_summary_infographic.png', dpi=300, bbox_inches='tight')
    print("Created: methodology_summary_infographic.png")

def main():
    """Create all visualizations"""
    print("=== CREATING LATEST RESULTS VISUALIZATIONS ===")
    print("Generating comprehensive visualizations for recent analysis results...\n")
    
    # Create all visualizations
    create_performance_evolution_plot()
    create_dual_methodology_comparison() 
    create_feature_selection_comparison()
    create_top_biomarkers_visualization()
    create_study_performance_heatmap()
    create_methodology_summary_infographic()
    
    print(f"\n=== VISUALIZATIONS COMPLETED ===")
    print("Created 6 comprehensive visualization files:")
    print("1. performance_evolution.png - Performance improvement timeline")
    print("2. dual_methodology_comparison.png - LOSO vs Stratified comparison")
    print("3. feature_selection_comparison.png - RFE vs other methods")
    print("4. top_biomarkers_visualization.png - Key biomarker Impact Scores")
    print("5. study_performance_analysis.png - Individual study performance")
    print("6. methodology_summary_infographic.png - Comprehensive overview")
    print("\nAll visualizations saved as high-resolution PNG files!")

if __name__ == "__main__":
    main()