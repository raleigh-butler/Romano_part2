#!/usr/bin/env python3
"""
Check 16S Data Type and Value Ranges
"""

import numpy as np

# Load a sample to check data type and range
with open('../Romano/16S-2/Taxonomy_16S.txt', 'r') as f:
    lines = f.readlines()[:50]
    
header = lines[0].strip().split('\t')
print(f'Header length: {len(header)} samples')

# Check data lines for non-zero values
all_values = []
non_zero_count = 0
total_count = 0

print("\nFirst few features with their abundance ranges:")
for i in range(1, min(20, len(lines))):
    parts = lines[i].strip().split('\t')
    feature_name = parts[0]
    abundances = []
    
    for x in parts[1:51]:  # Check first 50 samples
        if x != 'NA':
            val = float(x)
            abundances.append(val)
            all_values.append(val)
            if val > 0:
                non_zero_count += 1
            total_count += 1
    
    if abundances and max(abundances) > 0:
        print(f'{feature_name[:30]:30s} Range: {min(abundances):8.6f} - {max(abundances):8.6f}')

print(f"\nOverall data statistics:")
print(f"Total values checked: {total_count}")
print(f"Non-zero values: {non_zero_count} ({non_zero_count/total_count*100:.1f}%)")

if all_values:
    all_values = np.array(all_values)
    print(f"Value range: {np.min(all_values):.6f} to {np.max(all_values):.6f}")
    print(f"Mean value: {np.mean(all_values):.6f}")
    print(f"Median value: {np.median(all_values):.6f}")
    
    # Check if values look like relative abundances (0-1) or counts (>1)
    max_val = np.max(all_values)
    if max_val <= 1.0:
        print("Data appears to be RELATIVE ABUNDANCES (0-1 range)")
        print("Ratio features may not be meaningful with relative abundance data")
    else:
        print("Data appears to be RAW COUNTS (>1 values found)")
        print("Ratio features are appropriate for count data")