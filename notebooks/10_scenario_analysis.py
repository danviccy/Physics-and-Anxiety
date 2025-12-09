import pandas as pd
import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import json

print("=" * 70)
print("SCENARIO ANALYSIS: TESTING INTERVENTIONS")
print("=" * 70)

# ============================================================================
# LOAD FITTED PARAMETERS
# ============================================================================

with open('data/fitting_results.json', 'r') as f:
    results = json.load(f)

baseline_params = results['fitted_parameters']
print("\nBaseline (fitted) parameters:")
for key, val in baseline_params.items():
    print(f"  {key}: {val:.4f}")

# ============================================================================
# DEFINE ODE SYSTEM
# ============================================================================

def ode_system(y, t, params_dict):
    A, C, S = y
    alpha = params_dict['alpha']
    epsilon = params_dict['epsilon']
    gamma = params_dict['gamma']
    delta = params_dict['delta']
    sigma = params_dict['sigma']
    rho = params_dict['rho']
    
    dA = alpha * S * (1 - A) - epsilon * C * A
    dC = gamma * (1 - A) * (1 - C) - delta * A * C
    dS = sigma * (1 - S) - rho * S
    
    return [dA, dC, dS]

# ============================================================================
# LOAD REAL DATA FOR INITIAL CONDITIONS
# ============================================================================

df = pd.read_csv('data/data_with_scores.csv')
anxiety_pre_real = (df['anxiety_pre'].values - 1) / 4
confidence_pre_real = (df['confidence_pre'].values - 1) / 4

valid_idx = ~(np.isnan(anxiety_pre_real) | np.isnan(confidence_pre_real))
anxiety_pre_real = anxiety_pre_real[valid_idx]
confidence_pre_real = confidence_pre_real[valid_idx]

A0_avg = anxiety_pre_real.mean()
C0_avg = confidence_pre_real.mean()

# ============================================================================
# DEFINE INTERVENTION SCENARIOS
# ============================================================================

print("\n" + "=" * 70)
print("INTERVENTION SCENARIOS")
print("=" * 70)

scenarios = {
    'Baseline': baseline_params.copy(),
    
    'Mental Health Support': {
        **baseline_params,
        'epsilon': baseline_params['epsilon'] * 1.3  # 30% better protection from stress
    },
    
    'Improved Pedagogy': {
        **baseline_params,
        'gamma': baseline_params['gamma'] * 1.4  # 40% better learning to confidence conversion
    },
    
    'More Frequent Assessments': {
        **baseline_params,
        'sigma': baseline_params['sigma'] * 0.7  # 30% less stress accumulation
    }
}

print("\nScenario 1: BASELINE (no intervention)")
print("  - Current teaching practices")
print("  - Standard mental health support")

print("\nScenario 2: MENTAL HEALTH SUPPORT")
print(f"  - Enhanced counseling services")
print(f"  - Confidence protection: +30%")
print(f"  - epsilon: {baseline_params['epsilon']:.4f} → {scenarios['Mental Health Support']['epsilon']:.4f}")

print("\nScenario 3: IMPROVED PEDAGOGY")
print(f"  - Active learning, authentic problems")
print(f"  - Learning to confidence conversion: +40%")
print(f"  - gamma: {baseline_params['gamma']:.4f} → {scenarios['Improved Pedagogy']['gamma']:.4f}")

print("\nScenario 4: MORE FREQUENT ASSESSMENTS")
print(f"  - Low-stakes quizzes, faster feedback")
print(f"  - Baseline stress: -30%")
print(f"  - sigma: {baseline_params['sigma']:.4f} → {scenarios['More Frequent Assessments']['sigma']:.4f}")

# ============================================================================
# SIMULATE ALL SCENARIOS
# ============================================================================

print("\n" + "=" * 70)
print("SIMULATING SCENARIOS")
print("=" * 70)

t = np.linspace(0, 120, 500)
y0 = [A0_avg, C0_avg, 0.15]

results_scenarios = {}

for scenario_name, params in scenarios.items():
    print(f"\nSimulating: {scenario_name}...", end=" ")
    
    sol = odeint(ode_system, y0, t, args=(params,))
    
    A_traj = sol[:, 0]
    C_traj = sol[:, 1]
    S_traj = sol[:, 2]
    
    results_scenarios[scenario_name] = {
        'anxiety': A_traj,
        'confidence': C_traj,
        'stress': S_traj,
        'anxiety_change': A_traj[-1] - A_traj[0],
        'confidence_change': C_traj[-1] - C_traj[0],
        'anxiety_peak': A_traj.max(),
        'anxiety_peak_day': t[A_traj.argmax()],
    }
    
    print("✅")

# ============================================================================
# COMPARE OUTCOMES
# ============================================================================

print("\n" + "=" * 70)
print("SCENARIO COMPARISON")
print("=" * 70)

print(f"\n{'Scenario':<30} {'Anxiety Change':>15} {'Confidence Change':>18} {'Peak Anxiety':>15}")
print("-" * 80)

for scenario_name, data in results_scenarios.items():
    anx_change = data['anxiety_change']
    conf_change = data['confidence_change']
    peak_anx = data['anxiety_peak']
    
    print(f"{scenario_name:<30} {anx_change:>+14.4f} {conf_change:>+17.4f} {peak_anx:>14.4f}")

# ============================================================================
# VISUALIZE SCENARIOS
# ============================================================================

print("\nCreating visualizations...")

# Plot 1: ANXIETY TRAJECTORIES
fig = plt.figure(figsize=(12, 6))
colors = ['gray', '#FF6B6B', '#4ECDC4', '#45B7D1']
linestyles = ['-', '-', '-', '-']

for (scenario_name, data), color, ls in zip(results_scenarios.items(), colors, linestyles):
    plt.plot(t, data['anxiety'], linewidth=3, label=scenario_name, color=color, linestyle=ls)

plt.xlabel('Days into Semester', fontsize=12, fontweight='bold')
plt.ylabel('Anxiety Level', fontsize=12, fontweight='bold')
plt.title('Anxiety Trajectories: Comparing Interventions', fontsize=14, fontweight='bold')
plt.legend(fontsize=11, loc='best')
plt.grid(True, alpha=0.3)
plt.ylim([0, 1])
plt.xlim([0, 120])
plt.tight_layout()
plt.savefig('figures/06_anxiety_scenarios.png', dpi=150, bbox_inches='tight')
print("✅ Saved: figures/06_anxiety_scenarios.png")
plt.close()

# Plot 2: CONFIDENCE TRAJECTORIES
fig = plt.figure(figsize=(12, 6))

for (scenario_name, data), color, ls in zip(results_scenarios.items(), colors, linestyles):
    plt.plot(t, data['confidence'], linewidth=3, label=scenario_name, color=color, linestyle=ls)

plt.xlabel('Days into Semester', fontsize=12, fontweight='bold')
plt.ylabel('Confidence Level', fontsize=12, fontweight='bold')
plt.title('Confidence Trajectories: Comparing Interventions', fontsize=14, fontweight='bold')
plt.legend(fontsize=11, loc='best')
plt.grid(True, alpha=0.3)
plt.ylim([0, 1])
plt.xlim([0, 120])
plt.tight_layout()
plt.savefig('figures/07_confidence_scenarios.png', dpi=150, bbox_inches='tight')
print("✅ Saved: figures/07_confidence_scenarios.png")
plt.close()

# Plot 3: COMPARISON BAR CHART
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

scenario_names = list(results_scenarios.keys())
anxiety_changes = [results_scenarios[s]['anxiety_change'] for s in scenario_names]
confidence_changes = [results_scenarios[s]['confidence_change'] for s in scenario_names]

# Anxiety changes
colors_bar = ['gray', '#FF6B6B', '#4ECDC4', '#45B7D1']
axes[0].bar(range(len(scenario_names)), anxiety_changes, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=1.5)
axes[0].set_xticks(range(len(scenario_names)))
axes[0].set_xticklabels(scenario_names, rotation=45, ha='right')
axes[0].set_ylabel('Anxiety Change (Post - Pre)', fontsize=12, fontweight='bold')
axes[0].set_title('Anxiety Outcomes by Intervention', fontsize=13, fontweight='bold')
axes[0].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
axes[0].grid(True, alpha=0.3, axis='y')

# Confidence changes
axes[1].bar(range(len(scenario_names)), confidence_changes, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=1.5)
axes[1].set_xticks(range(len(scenario_names)))
axes[1].set_xticklabels(scenario_names, rotation=45, ha='right')
axes[1].set_ylabel('Confidence Change (Post - Pre)', fontsize=12, fontweight='bold')
axes[1].set_title('Confidence Outcomes by Intervention', fontsize=13, fontweight='bold')
axes[1].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figures/08_scenario_comparison.png', dpi=150, bbox_inches='tight')
print("✅ Saved: figures/08_scenario_comparison.png")
plt.close()

# ============================================================================
# SAVE RESULTS
# ============================================================================

scenario_results = {}
for scenario_name, data in results_scenarios.items():
    scenario_results[scenario_name] = {
        'anxiety_change': float(data['anxiety_change']),
        'confidence_change': float(data['confidence_change']),
        'anxiety_peak': float(data['anxiety_peak']),
        'anxiety_peak_day': float(data['anxiety_peak_day'])
    }

with open('data/scenario_results.json', 'w') as f:
    json.dump(scenario_results, f, indent=2)

print("\n✅ Scenario results saved to: data/scenario_results.json")

print("\n" + "=" * 70)
print("✅ SCENARIO ANALYSIS COMPLETE!")
print("=" * 70)
print("\nKey findings:")
print("- Which intervention reduces anxiety most?")
print("- Which intervention increases confidence most?")
print("- What are the implications for physics education?")
