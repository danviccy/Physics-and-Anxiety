import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 70)
print("CREATING VISUALIZATIONS")
print("=" * 70)

# Load data with scores
df = pd.read_csv('data/data_with_scores.csv')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

# Create figure with 4 subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Confidence Distribution (Pre vs Post)
ax1 = axes[0, 0]
ax1.hist(df['confidence_pre'].dropna(), bins=30, alpha=0.6, label='Pre', color='blue', edgecolor='black')
ax1.hist(df['confidence_post'].dropna(), bins=30, alpha=0.6, label='Post', color='orange', edgecolor='black')
ax1.set_xlabel('Confidence Score (1-5)')
ax1.set_ylabel('Frequency')
ax1.set_title('Distribution of Confidence: Pre vs Post')
ax1.legend()

# Plot 2: Anxiety Distribution (Pre vs Post)
ax2 = axes[0, 1]
ax2.hist(df['anxiety_pre'].dropna(), bins=30, alpha=0.6, label='Pre', color='red', edgecolor='black')
ax2.hist(df['anxiety_post'].dropna(), bins=30, alpha=0.6, label='Post', color='orange', edgecolor='black')
ax2.set_xlabel('Anxiety Score (1-5)')
ax2.set_ylabel('Frequency')
ax2.set_title('Distribution of Anxiety: Pre vs Post')
ax2.legend()

# Plot 3: Confidence Change
ax3 = axes[1, 0]
ax3.hist(df['confidence_change'].dropna(), bins=30, color='green', alpha=0.7, edgecolor='black')
ax3.axvline(x=0, color='red', linestyle='--', linewidth=2, label='No change')
ax3.axvline(x=df['confidence_change'].mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {df["confidence_change"].mean():.2f}')
ax3.set_xlabel('Confidence Change (Post - Pre)')
ax3.set_ylabel('Frequency')
ax3.set_title('Distribution of Confidence Change')
ax3.legend()

# Plot 4: Anxiety Change
ax4 = axes[1, 1]
ax4.hist(df['anxiety_change'].dropna(), bins=30, color='purple', alpha=0.7, edgecolor='black')
ax4.axvline(x=0, color='red', linestyle='--', linewidth=2, label='No change')
ax4.axvline(x=df['anxiety_change'].mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {df["anxiety_change"].mean():.2f}')
ax4.set_xlabel('Anxiety Change (Post - Pre)')
ax4.set_ylabel('Frequency')
ax4.set_title('Distribution of Anxiety Change')
ax4.legend()

plt.tight_layout()
plt.savefig('figures/anxiety_confidence_distributions.png', dpi=150, bbox_inches='tight')
print("✅ Saved: figures/anxiety_confidence_distributions.png")
plt.show()

# Plot 2: Scatter plot - Anxiety vs Confidence (Pre)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
ax1.scatter(df['confidence_pre'], df['anxiety_pre'], alpha=0.3, s=20)
ax1.set_xlabel('Confidence (Pre)')
ax1.set_ylabel('Anxiety (Pre)')
ax1.set_title('Anxiety vs Confidence - Pre Course')
ax1.grid(True)

# Add correlation
corr_pre = df['confidence_pre'].corr(df['anxiety_pre'])
ax1.text(0.05, 0.95, f'Correlation: {corr_pre:.2f}', transform=ax1.transAxes, 
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax2 = axes[1]
ax2.scatter(df['confidence_post'], df['anxiety_post'], alpha=0.3, s=20, color='orange')
ax2.set_xlabel('Confidence (Post)')
ax2.set_ylabel('Anxiety (Post)')
ax2.set_title('Anxiety vs Confidence - Post Course')
ax2.grid(True)

# Add correlation
corr_post = df['confidence_post'].corr(df['anxiety_post'])
ax2.text(0.05, 0.95, f'Correlation: {corr_post:.2f}', transform=ax2.transAxes, 
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('figures/anxiety_vs_confidence.png', dpi=150, bbox_inches='tight')
print("✅ Saved: figures/anxiety_vs_confidence.png")
plt.show()

print("\n✅ ALL VISUALIZATIONS CREATED!")
