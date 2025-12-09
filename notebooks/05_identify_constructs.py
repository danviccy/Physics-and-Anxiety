import pandas as pd

# Load merged data
df = pd.read_csv('data/merged_data.csv')

print("=" * 70)
print("UNDERSTANDING THE SURVEY QUESTIONS")
print("=" * 70)

# Get all question columns from pre-survey
pre_questions = [col for col in df.columns if col.startswith('q') and col.endswith('_pre')]
post_questions = [col for col in df.columns if col.startswith('q') and col.endswith('_post')]

print(f"\nPre-survey questions found: {len(pre_questions)}")
print(f"Post-survey questions found: {len(post_questions)}")

print(f"\nPre-survey question list:")
print(sorted(set([col.replace('_pre', '') for col in pre_questions])))

print(f"\nPost-survey question list:")
print(sorted(set([col.replace('_post', '') for col in post_questions])))

# Look at data types and ranges
print("\n" + "=" * 70)
print("SAMPLE QUESTION DATA")
print("=" * 70)

for col in pre_questions[:5]:
    print(f"\n{col}:")
    print(f"  Data type: {df[col].dtype}")
    print(f"  Non-null count: {df[col].notna().sum()}")
    print(f"  Missing values: {df[col].isna().sum()}")
    print(f"  Min value: {df[col].min()}")
    print(f"  Max value: {df[col].max()}")
    print(f"  Mean value: {df[col].mean():.2f}")
    print(f"  Unique values: {sorted(df[col].dropna().unique())}")
