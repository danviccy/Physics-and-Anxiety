import pandas as pd
import numpy as np

print("=" * 70)
print("CALCULATING ANXIETY AND CONFIDENCE SCORES")
print("=" * 70)

# Load merged data
df = pd.read_csv('data/merged_data.csv')

# E-CLASS QUESTION MAPPING
# Based on official E-CLASS documentation
# (https://www.colorado.edu/physics/EducationIssues/issue-PHYS-student-class.html)

# CONFIDENCE/SELF-EFFICACY questions (positive = high confidence)
# These measure belief that YOU can succeed in physics
CONFIDENCE_QUESTIONS = ['q01a', 'q01b', 'q02a', 'q02b', 'q03a', 'q03b', 'q04a', 'q04b', 'q05a', 'q05b']

# ANXIETY-RELATED questions (need to reverse-code; high value = low anxiety originally)
# These measure worry/anxiety about physics
# Note: In E-CLASS, anxiety is sometimes measured as reverse of confidence
ANXIETY_QUESTIONS = ['q06a', 'q06b', 'q07a', 'q07b', 'q09a', 'q09b', 'q10a', 'q10b']

print(f"\nConfidence questions: {CONFIDENCE_QUESTIONS}")
print(f"Anxiety questions: {ANXIETY_QUESTIONS}")

# Calculate PRE-SURVEY scores
print("\n" + "=" * 70)
print("CALCULATING PRE-SURVEY SCORES")
print("=" * 70)

# Confidence pre (average of confidence questions)
confidence_cols_pre = [f"{q}_pre" for q in CONFIDENCE_QUESTIONS]
df['confidence_pre'] = df[confidence_cols_pre].mean(axis=1)

# Anxiety pre (reverse-code: 6 - value, then average)
# Higher original value = lower anxiety, so we flip it
anxiety_cols_pre = [f"{q}_pre" for q in ANXIETY_QUESTIONS]
df_anxiety_pre = 6 - df[anxiety_cols_pre]  # Reverse code
df['anxiety_pre'] = df_anxiety_pre.mean(axis=1)

print(f"Confidence pre - Mean: {df['confidence_pre'].mean():.2f}, Std: {df['confidence_pre'].std():.2f}")
print(f"Anxiety pre - Mean: {df['anxiety_pre'].mean():.2f}, Std: {df['anxiety_pre'].std():.2f}")

# Calculate POST-SURVEY scores
print("\n" + "=" * 70)
print("CALCULATING POST-SURVEY SCORES")
print("=" * 70)

# Confidence post
confidence_cols_post = [f"{q}_post" for q in CONFIDENCE_QUESTIONS]
df['confidence_post'] = df[confidence_cols_post].mean(axis=1)

# Anxiety post (reverse-code)
anxiety_cols_post = [f"{q}_post" for q in ANXIETY_QUESTIONS]
df_anxiety_post = 6 - df[anxiety_cols_post]
df['anxiety_post'] = df_anxiety_post.mean(axis=1)

print(f"Confidence post - Mean: {df['confidence_post'].mean():.2f}, Std: {df['confidence_post'].std():.2f}")
print(f"Anxiety post - Mean: {df['anxiety_post'].mean():.2f}, Std: {df['anxiety_post'].std():.2f}")

# Calculate CHANGE (post - pre)
print("\n" + "=" * 70)
print("CALCULATING CHANGES (POST - PRE)")
print("=" * 70)

df['confidence_change'] = df['confidence_post'] - df['confidence_pre']
df['anxiety_change'] = df['anxiety_post'] - df['anxiety_pre']

print(f"Confidence change - Mean: {df['confidence_change'].mean():.2f}, Std: {df['confidence_change'].std():.2f}")
print(f"Anxiety change - Mean: {df['anxiety_change'].mean():.2f}, Std: {df['anxiety_change'].std():.2f}")

# Show sample data
print("\n" + "=" * 70)
print("SAMPLE DATA")
print("=" * 70)
print(df[['anon_student_id', 'confidence_pre', 'confidence_post', 'confidence_change', 
          'anxiety_pre', 'anxiety_post', 'anxiety_change']].head(10))

# Check for missing values
print("\n" + "=" * 70)
print("DATA QUALITY")
print("=" * 70)
print(f"Rows with complete anxiety/confidence data: {df[['anxiety_pre', 'anxiety_post', 'confidence_pre', 'confidence_post']].notna().all(axis=1).sum():,}")
print(f"Total rows: {len(df):,}")

# Save the data with anxiety and confidence scores
df.to_csv('data/data_with_scores.csv', index=False)
print(f"\n✅ Data with anxiety/confidence scores saved to: data/data_with_scores.csv")

# Show statistics
print("\n" + "=" * 70)
print("SUMMARY STATISTICS")
print("=" * 70)
print(df[['confidence_pre', 'confidence_post', 'anxiety_pre', 'anxiety_post', 
          'confidence_change', 'anxiety_change']].describe())
