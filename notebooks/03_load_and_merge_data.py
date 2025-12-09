import pandas as pd
import numpy as np

print("=" * 70)
print("LOADING E-CLASS DATASET (3 FILES)")
print("=" * 70)

# Load the three files
anon_cis = pd.read_csv('data/anon_cis.csv')
anon_pre = pd.read_csv('data/anon_pre.csv')
anon_post = pd.read_csv('data/anon_post.csv')

print("\n1️⃣  ANON_CIS FILE (Student Demographics):")
print(f"   Shape: {anon_cis.shape}")
print(f"   Columns: {list(anon_cis.columns)}")
print(anon_cis.head())

print("\n2️⃣  PRE.CSV FILE (Pre-Course Survey):")
print(f"   Shape: {anon_pre.shape}")
print(f"   Columns: {list(anon_pre.columns)}")
print(anon_pre.head())

print("\n3️⃣  POST.CSV FILE (Post-Course Survey):")
print(f"   Shape: {anon_post.shape}")
print(f"   Columns: {list(anon_post.columns)}")
print(anon_post.head())
