#!/usr/bin/env python3
"""
Fix Abs_Impact_Score column to contain absolute values
"""
import pandas as pd

# Load the file
df = pd.read_csv('high_performer_biomarker_impact_scores.tsv', sep='\t')

print('=== FIXING ABS_IMPACT_SCORE COLUMN ===')
print(f'Total biomarkers: {len(df)}')

# Check for negative impact scores
negative_rows = df[df['Impact_Score'] < 0]
print(f'Biomarkers with negative Impact_Score: {len(negative_rows)}')

if len(negative_rows) > 0:
    print('\nNegative Impact_Score biomarkers:')
    for idx, row in negative_rows.iterrows():
        biomarker = row['Biomarker']
        impact = row['Impact_Score'] 
        abs_impact = row['Abs_Impact_Score']
        print(f'  {biomarker}: Impact_Score={impact:.2f}, Current Abs_Impact_Score={abs_impact:.2f}')

# Update Abs_Impact_Score to be absolute values
df['Abs_Impact_Score'] = df['Impact_Score'].abs()

# Save the updated file
df.to_csv('high_performer_biomarker_impact_scores.tsv', sep='\t', index=False)

print(f'\n✓ Updated Abs_Impact_Score column for all {len(df)} biomarkers')
print('✓ Abs_Impact_Score now contains absolute values of Impact_Score')

# Verify the update by checking a few examples
print('\n=== VERIFICATION ===')
if len(negative_rows) > 0:
    print('Updated negative Impact_Score biomarkers:')
    for idx, row in negative_rows.iterrows():
        biomarker = row['Biomarker']
        original_impact = row['Impact_Score'] 
        # Get updated value
        updated_abs = df.loc[idx, 'Abs_Impact_Score']
        print(f'  {biomarker}: Impact_Score={original_impact:.2f}, New Abs_Impact_Score={updated_abs:.2f}')

print('\nFile successfully updated!')