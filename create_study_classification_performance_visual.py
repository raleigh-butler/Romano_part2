#!/usr/bin/env python3
"""
Study Classification Performance Visualization
=============================================

Creates visualization showing LOSO classification performance for each of the 17 studies
using data from the comprehensive dual analysis run. Shows performance ranking,
sample sizes, and high-performer vs low-performer distinction.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")

def create_study_classification_performance_visual():
    """Create comprehensive study classification performance visualization"""
    
    # LOSO Performance data from dual_analysis_loso_vs_stratified.py output
    # (These are the exact values from the comprehensive analysis)
    studies = ['Aho', 'Cirstea', 'Heintz_Bushart', 'Hopfner', 'Jo', 'Kenna', 
               'Keshavarzian', 'Lubomski', 'Nishiwaki', 'Petrov', 'Pietrucci', 
               'Qian', 'Tan', 'Wallen151', 'Wallen251', 'Weis', 'Zhang']
    
    performance = [0.711, 0.549, 0.552, 0.394, 0.722, 0.578, 0.677, 0.445, 0.659, 
                   0.714, 0.489, 0.600, 0.687, 0.544, 0.458, 0.701, 0.799]
    
    sample_sizes = [131, 300, 64, 55, 172, 133, 65, 184, 360, 161, 152, 90, 
                    200, 326, 507, 64, 200]
    
    # Calculate PD/HC split (approximate from comprehensive analysis)
    pd_counts = [67, 197, 26, 29, 88, 86, 34, 103, 223, 94, 80, 45, 
                 104, 196, 323, 39, 63]
    hc_counts = [64, 103, 38, 26, 84, 47, 31, 81, 137, 67, 72, 45, 
                 96, 130, 184, 25, 137]
    
    # Convert performance to percentage
    performance_pct = [p * 100 for p in performance]
    
    # Create comprehensive figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Individual Study LOSO Classification Performance Analysis\n(17-Study Comprehensive Dataset)', 
                 fontsize=16, fontweight='bold', y=0.95)
    
    # 1. Main performance ranking (top left)
    # Sort by performance
    sorted_indices = np.argsort(performance)[::-1]  # Descending order
    sorted_studies = [studies[i] for i in sorted_indices]
    sorted_performance = [performance_pct[i] for i in sorted_indices]
    sorted_sample_sizes = [sample_sizes[i] for i in sorted_indices]
    
    # Color coding based on performance thresholds
    colors = []
    for perf in sorted_performance:
        if perf >= 70:
            colors.append('#2E8B57')  # Dark green for excellent (>=70%)
        elif perf >= 65:
            colors.append('#32CD32')  # Green for high-performers (>=65%)
        elif perf >= 60:
            colors.append('#FFD700')  # Gold for moderate (>=60%)
        elif perf >= 55:
            colors.append('#FF8C00')  # Orange for fair (>=55%)
        else:
            colors.append('#DC143C')  # Red for poor (<55%)
    
    bars1 = ax1.bar(range(len(sorted_studies)), sorted_performance, 
                    color=colors, alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for i, (bar, perf) in enumerate(zip(bars1, sorted_performance)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{perf:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    # Add performance threshold lines
    ax1.axhline(y=65, color='blue', linestyle='--', linewidth=2, alpha=0.7, 
                label='High-Performer Threshold (65%)')
    ax1.axhline(y=60.5, color='purple', linestyle=':', linewidth=2, alpha=0.7,
                label='Mean LOSO Performance (60.5%)')
    ax1.axhline(y=50, color='red', linestyle=':', linewidth=1, alpha=0.7,
                label='Random Chance (50%)')
    
    ax1.set_ylabel('LOSO AUC Performance (%)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Study (Ranked by Performance)', fontsize=12, fontweight='bold')
    ax1.set_title('Individual Study LOSO Performance\n(Ranked from Best to Worst)', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(sorted_studies)))
    ax1.set_xticklabels(sorted_studies, rotation=45, ha='right')
    ax1.legend(loc='upper right')
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(30, 85)
    
    # Add high-performer box
    ax1.axvspan(-0.5, 7.5, alpha=0.2, color='green', label='High-Performers (8 studies)')
    ax1.text(4, 35, 'HIGH-PERFORMERS\\n(≥65% AUC)\\n8 Studies', ha='center', va='center',
             fontsize=10, fontweight='bold', 
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.8))
    
    # 2. Performance vs Sample Size (top right)
    ax2.scatter(sample_sizes, performance_pct, c=colors, s=100, alpha=0.8, edgecolors='black')
    
    # Add study labels
    for i, study in enumerate(studies):
        ax2.annotate(study, (sample_sizes[i], performance_pct[i]), 
                    xytext=(3, 3), textcoords='offset points', fontsize=8)
    
    # Add correlation line
    z = np.polyfit(sample_sizes, performance_pct, 1)
    p = np.poly1d(z)
    ax2.plot(sample_sizes, p(sample_sizes), "r--", alpha=0.8, linewidth=2)
    
    # Calculate correlation
    correlation = np.corrcoef(sample_sizes, performance_pct)[0, 1]
    
    ax2.axhline(y=65, color='blue', linestyle='--', linewidth=2, alpha=0.7)
    ax2.set_xlabel('Sample Size', fontsize=12, fontweight='bold')
    ax2.set_ylabel('LOSO AUC Performance (%)', fontsize=12, fontweight='bold')
    ax2.set_title(f'Performance vs Sample Size\\n(Correlation: {correlation:.3f})', fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3)
    ax2.set_ylim(35, 85)
    
    # Add interpretation text
    interpretation = "Weak negative correlation:\\nLarger studies don't\\nnecessarily perform better"
    ax2.text(0.98, 0.02, interpretation, transform=ax2.transAxes, fontsize=9,
             verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # 3. Performance distribution histogram (bottom left)
    ax3.hist(performance_pct, bins=12, alpha=0.7, color='skyblue', edgecolor='black')
    ax3.axvline(x=65, color='blue', linestyle='--', linewidth=2, alpha=0.7, 
                label='High-Performer Threshold')
    ax3.axvline(x=np.mean(performance_pct), color='red', linestyle='-', linewidth=2,
                label=f'Mean: {np.mean(performance_pct):.1f}%')
    
    ax3.set_xlabel('LOSO AUC Performance (%)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Number of Studies', fontsize=12, fontweight='bold')
    ax3.set_title('Distribution of Study Performance\\n(Histogram)', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # Add statistics
    stats_text = f'Studies ≥65%: {sum(1 for p in performance_pct if p >= 65)}/17\\nMean: {np.mean(performance_pct):.1f}%\\nStd: {np.std(performance_pct):.1f}%\\nRange: {min(performance_pct):.1f}% - {max(performance_pct):.1f}%'
    ax3.text(0.98, 0.98, stats_text, transform=ax3.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # 4. High-performers vs Low-performers comparison (bottom right)
    high_performers = [perf for perf in performance_pct if perf >= 65]
    low_performers = [perf for perf in performance_pct if perf < 65]
    
    # Create box plot comparison
    box_data = [high_performers, low_performers]
    box_labels = [f'High-Performers\\n(≥65%)\\nn={len(high_performers)}', 
                  f'Low-Performers\\n(<65%)\\nn={len(low_performers)}']
    
    bp = ax4.boxplot(box_data, labels=box_labels, patch_artist=True)
    
    # Color the boxes
    bp['boxes'][0].set_facecolor('lightgreen')
    bp['boxes'][1].set_facecolor('lightcoral')
    
    # Add individual points
    for i, data in enumerate(box_data):
        x_pos = [i+1] * len(data)
        ax4.scatter(x_pos, data, alpha=0.7, s=50, color='darkblue')
    
    ax4.set_ylabel('LOSO AUC Performance (%)', fontsize=12, fontweight='bold')
    ax4.set_title('High-Performers vs Low-Performers\\n(Box Plot Comparison)', fontsize=14, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    ax4.set_ylim(35, 85)
    
    # Add means
    high_mean = np.mean(high_performers)
    low_mean = np.mean(low_performers)
    ax4.text(1, high_mean + 2, f'Mean: {high_mean:.1f}%', ha='center', 
             fontweight='bold', color='darkgreen')
    ax4.text(2, low_mean + 2, f'Mean: {low_mean:.1f}%', ha='center', 
             fontweight='bold', color='darkred')
    
    # Add statistical comparison
    gap = high_mean - low_mean
    ax4.text(0.5, 0.02, f'Performance Gap: {gap:.1f} percentage points\\nHigh-performers show {gap/low_mean*100:.1f}% relative improvement', 
             transform=ax4.transAxes, fontsize=10, ha='center', va='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('study_classification_performance_analysis.png', dpi=300, bbox_inches='tight')
    print("Created: study_classification_performance_analysis.png")
    
    # Create summary table
    create_performance_summary_table(studies, performance_pct, sample_sizes, pd_counts, hc_counts)

def create_performance_summary_table(studies, performance_pct, sample_sizes, pd_counts, hc_counts):
    """Create detailed performance summary table"""
    
    # Create DataFrame
    data = {
        'Study': studies,
        'LOSO_AUC_Pct': performance_pct,
        'Total_Samples': sample_sizes,
        'PD_Count': pd_counts,
        'HC_Count': hc_counts,
        'PD_Percentage': [pd/(pd+hc)*100 for pd, hc in zip(pd_counts, hc_counts)],
        'Performance_Category': ['High-Performer' if p >= 65 else 'Low-Performer' for p in performance_pct]
    }
    
    df = pd.DataFrame(data)
    df = df.sort_values('LOSO_AUC_Pct', ascending=False)
    
    # Create table visualization
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare table data
    table_data = []
    headers = ['Rank', 'Study', 'LOSO AUC (%)', 'Category', 'Total Samples', 'PD Count', 'HC Count', 'PD %']
    
    for i, row in df.iterrows():
        rank = list(df.index).index(i) + 1
        table_data.append([
            rank,
            row['Study'],
            f"{row['LOSO_AUC_Pct']:.1f}",
            row['Performance_Category'],
            row['Total_Samples'],
            row['PD_Count'],
            row['HC_Count'],
            f"{row['PD_Percentage']:.1f}"
        ])
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers,
                     cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    
    # Color coding
    for i in range(len(table_data)):
        row_idx = i + 1  # +1 because of header
        category = table_data[i][3]
        
        if category == 'High-Performer':
            for j in range(len(headers)):
                table[(row_idx, j)].set_facecolor('#90EE90')  # Light green
        else:
            for j in range(len(headers)):
                table[(row_idx, j)].set_facecolor('#FFB6C1')  # Light pink
    
    # Header styling
    for j in range(len(headers)):
        table[(0, j)].set_facecolor('#4CAF50')
        table[(0, j)].set_text_props(weight='bold', color='white')
    
    plt.title('Comprehensive Study Performance Summary\\n(LOSO Cross-Validation Results)', 
              fontsize=16, fontweight='bold', pad=20)
    
    # Add summary statistics
    high_performer_count = sum(1 for p in performance_pct if p >= 65)
    summary_text = f"""
Summary Statistics:
• High-Performers (≥65%): {high_performer_count}/17 studies ({high_performer_count/17*100:.1f}%)
• Mean Performance: {np.mean(performance_pct):.1f}% ± {np.std(performance_pct):.1f}%
• Best Performance: {max(performance_pct):.1f}% (Zhang)
• Worst Performance: {min(performance_pct):.1f}% (Hopfner)
• Performance Range: {max(performance_pct) - min(performance_pct):.1f} percentage points
"""
    
    plt.figtext(0.5, 0.02, summary_text, ha='center', va='bottom', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.savefig('study_performance_summary_table.png', dpi=300, bbox_inches='tight')
    print("Created: study_performance_summary_table.png")

def main():
    """Generate study classification performance visualizations"""
    print("=== STUDY CLASSIFICATION PERFORMANCE VISUALIZATION ===")
    print("Creating comprehensive visualization of LOSO performance across 17 studies\\n")
    
    create_study_classification_performance_visual()
    
    print(f"\\n=== VISUALIZATION COMPLETED ===")
    print("✓ Study classification performance analysis completed")
    print("✓ LOSO AUC performance data from comprehensive 17-study analysis")
    print("✓ High-performer vs low-performer comparison created")
    print("✓ Performance ranking and distribution analysis generated")
    print("✓ Sample size correlation analysis included")
    print("✓ Summary table with detailed statistics created")

if __name__ == "__main__":
    main()