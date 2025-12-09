import pandas as pd
import numpy as np

print("=" * 70)
print("MERGING PRE AND POST SURVEY DATA")
print("=" * 70)

# Load the files with CORRECT filenames
pre = pd.read_csv('data/anon_pre.csv')
post = pd.read_csv('data/anon_post.csv')
cis = pd.read_csv('data/anon_cis.csv')

print(f"Pre-survey loaded: {len(pre):,} rows, {len(pre.columns)} columns")
print(f"Post-survey loaded: {len(post):,} rows, {len(post.columns)} columns")
print(f"CIS data loaded: {len(cis):,} rows, {len(cis.columns)} columns")

# Merge pre and post on student ID
# This creates one row per student with both pre and post responses
df = pre.merge(post, on='anon_student_id', suffixes=('_pre', '_post'), how='inner')

print(f"\n" + "=" * 70)
print("MERGE RESULTS")
print("=" * 70)
print(f"Pre-survey responses: {len(pre):,}")
print(f"Post-survey responses: {len(post):,}")
print(f"Students with BOTH pre and post: {len(df):,}")

print(f"\nMerged dataset shape: {df.shape}")
print(f"Total rows: {len(df):,}")
print(f"Total columns: {df.shape[1]}")

# Show sample data
print(f"\nFirst row of merged data:")
print(df.iloc[0])

# Save the merged data
df.to_csv('data/merged_data.csv', index=False)
print(f"\n✅ Merged data saved to: data/merged_data.csv")
