import pandas as pd
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("PARAMETER FITTING: CALIBRATING MODEL TO REAL E-CLASS DATA")
print("=" * 70)

# ============================================================================
# PART 1: LOAD REAL DATA
# ============================================================================

print("\nLoading real E-CLASS data...")
df = pd.read_csv('data/data_with_scores.csv')

# Extract key variables (normalize from 1-5 scale to 0-1 scale)
# Scale: (value - 1) / 4 converts 1-5 range to 0-1 range
anxiety_pre_real = (df['anxiety_pre'].values - 1) / 4
anxiety_post_real = (df['anxiety_post'].values - 1) / 4
confidence_pre_real = (df['confidence_pre'].values - 1) / 4
confidence_post_real = (df['confidence_post'].values - 1) / 4

# Remove NaN values
valid_idx = ~(np.isnan(anxiety_pre_real) | np.isnan(anxiety_post_real) | 
              np.isnan(confidence_pre_real) | np.isnan(confidence_post_real))

anxiety_pre_real = anxiety_pre_real[valid_idx]
anxiety_post_real = anxiety_post_real[valid_idx]
confidence_pre_real = confidence_pre_real[valid_idx]
confidence_post_real = confidence_post_real[valid_idx]

print(f"Valid student records: {len(anxiety_pre_real):,}")

# Calculate real changes
anxiety_change_real = anxiety_post_real - anxiety_pre_real
confidence_change_real = confidence_post_real - confidence_pre_real

print(f"\n" + "=" * 70)
print("REAL DATA STATISTICS (E-CLASS)")
print("=" * 70)

print(f"\nANXIETY (0-1 scale):")
print(f"  Pre-course: {anxiety_pre_real.mean():.4f} ± {anxiety_pre_real.std():.4f}")
print(f"  Post-course: {anxiety_post_real.mean():.4f} ± {anxiety_post_real.std():.4f}")
print(f"  Average change: {anxiety_change_real.mean():+.4f} ± {anxiety_change_real.std():.4f}")

print(f"\nCONFIDENCE (0-1 scale):")
print(f"  Pre-course: {confidence_pre_real.mean():.4f} ± {confidence_pre_real.std():.4f}")
print(f"  Post-course: {confidence_post_real.mean():.4f} ± {confidence_post_real.std():.4f}")
print(f"  Average change: {confidence_change_real.mean():+.4f} ± {confidence_change_real.std():.4f}")

# ============================================================================
# PART 2: DEFINE ODE SYSTEM
# ============================================================================

def ode_system(y, t, params):
    """ODE system with bounded dynamics"""
    A, C, S = y
    alpha, epsilon, gamma, delta, sigma, rho = params
    
    dA = alpha * S * (1 - A) - epsilon * C * A
    dC = gamma * (1 - A) * (1 - C) - delta * A * C
    dS = sigma * (1 - S) - rho * S
    
    return [dA, dC, dS]


def predict_semester_changes(params, n_students=500):
    """
    Predict anxiety and confidence changes over 120-day semester
    Uses sample of real student initial conditions
    """
    t = np.linspace(0, 120, 100)  # 120-day semester
    
    anxiety_changes = []
    confidence_changes = []
    
    # Use actual student initial conditions
    for i in range(min(n_students, len(anxiety_pre_real))):
        A0 = anxiety_pre_real[i]
        C0 = confidence_pre_real[i]
        S0 = 0.15  # Small initial stress
        
        y0 = [A0, C0, S0]
        
        try:
            sol = odeint(ode_system, y0, t, args=(params,))
            A_final = sol[-1, 0]
            C_final = sol[-1, 1]
            
            anxiety_changes.append(A_final - A0)
            confidence_changes.append(C_final - C0)
        except:
            continue
    
    if len(anxiety_changes) == 0:
        return 0, 0
    
    return np.mean(anxiety_changes), np.mean(confidence_changes)


def loss_function(params_array):
    """
    Loss function: how well do predictions match real data?
    Lower loss = better fit
    """
    params = params_array
    
    # Ensure all parameters are positive
    if any(p < 0 for p in params):
        return 1e10
    
    # Predict changes
    pred_anx_change, pred_conf_change = predict_semester_changes(params, n_students=300)
    
    # Target changes from real data
    target_anx_change = anxiety_change_real.mean()
    target_conf_change = confidence_change_real.mean()
    
    # Calculate error
    error = (pred_anx_change - target_anx_change)**2 + \
            (pred_conf_change - target_conf_change)**2
    
    return error


# ============================================================================
# PART 3: OPTIMIZE PARAMETERS
# ============================================================================

print("\n" + "=" * 70)
print("OPTIMIZING PARAMETERS")
print("=" * 70)

# Initial parameter guess
x0 = np.array([0.15, 0.10, 0.20, 0.12, 0.20, 0.15])

# Parameter bounds
bounds = [(0.01, 0.50),   # alpha (stress -> anxiety)
          (0.01, 0.50),   # epsilon (confidence protection)
          (0.01, 0.50),   # gamma (performance -> confidence)
          (0.01, 0.50),   # delta (anxiety -> confidence erosion)
          (0.01, 0.50),   # sigma (baseline stress)
          (0.01, 0.50)]   # rho (stress recovery)

print("\nStarting optimization...")
print("This will test many parameter combinations (may take 10-15 minutes)...\n")

result = minimize(
    loss_function,
    x0,
    method='L-BFGS-B',
    bounds=bounds,
    options={'maxiter': 150, 'ftol': 1e-5}
)

print(f"\n✅ Optimization complete!")
print(f"   Success: {result.success}")
print(f"   Final loss: {result.fun:.6f}")

# ============================================================================
# PART 4: EXTRACT AND DISPLAY FITTED PARAMETERS
# ============================================================================

fitted_params = result.x
param_names = ['alpha', 'epsilon', 'gamma', 'delta', 'sigma', 'rho']

print("\n" + "=" * 70)
print("FITTED PARAMETERS")
print("=" * 70)

for name, val in zip(param_names, fitted_params):
    print(f"  {name:12s}: {val:.4f}")

# ============================================================================
# PART 5: VALIDATE FIT
# ============================================================================

print("\n" + "=" * 70)
print("MODEL VALIDATION")
print("=" * 70)

pred_anx_change, pred_conf_change = predict_semester_changes(fitted_params, n_students=500)
target_anx_change = anxiety_change_real.mean()
target_conf_change = confidence_change_real.mean()

print(f"\nANXIETY CHANGE:")
print(f"  Real data: {target_anx_change:+.4f}")
print(f"  Model prediction: {pred_anx_change:+.4f}")
print(f"  Error: {abs(pred_anx_change - target_anx_change):.4f}")

print(f"\nCONFIDENCE CHANGE:")
print(f"  Real data: {target_conf_change:+.4f}")
print(f"  Model prediction: {pred_conf_change:+.4f}")
print(f"  Error: {abs(pred_conf_change - target_conf_change):.4f}")

# ============================================================================
# PART 6: VISUALIZE FIT
# ============================================================================

print("\nCreating visualization...")

t = np.linspace(0, 120, 500)

# Use average initial conditions
A0_avg = anxiety_pre_real.mean()
C0_avg = confidence_pre_real.mean()
S0_avg = 0.15

y0 = [A0_avg, C0_avg, S0_avg]
sol = odeint(ode_system, y0, t, args=(fitted_params,))

A_model = sol[:, 0]
C_model = sol[:, 1]

# Create comparison plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Anxiety
axes[0].plot(t, A_model, 'r-', linewidth=3, label='Model prediction', zorder=3)
axes[0].axhline(y=anxiety_pre_real.mean(), color='gray', linestyle='--', linewidth=2.5, 
                label=f'Real pre-course: {anxiety_pre_real.mean():.3f}')
axes[0].axhline(y=anxiety_post_real.mean(), color='orange', linestyle='--', linewidth=2.5,
                label=f'Real post-course: {anxiety_post_real.mean():.3f}')
axes[0].fill_between(t, A_model, alpha=0.2, color='red')
axes[0].set_xlabel('Days', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Anxiety Level', fontsize=12, fontweight='bold')
axes[0].set_title('Model Fit: Anxiety Trajectory', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim([0, 1])
axes[0].set_xlim([0, 120])

# Confidence
axes[1].plot(t, C_model, 'g-', linewidth=3, label='Model prediction', zorder=3)
axes[1].axhline(y=confidence_pre_real.mean(), color='gray', linestyle='--', linewidth=2.5,
                label=f'Real pre-course: {confidence_pre_real.mean():.3f}')
axes[1].axhline(y=confidence_post_real.mean(), color='orange', linestyle='--', linewidth=2.5,
                label=f'Real post-course: {confidence_post_real.mean():.3f}')
axes[1].fill_between(t, C_model, alpha=0.2, color='green')
axes[1].set_xlabel('Days', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Confidence Level', fontsize=12, fontweight='bold')
axes[1].set_title('Model Fit: Confidence Trajectory', fontsize=13, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim([0, 1])
axes[1].set_xlim([0, 120])

plt.tight_layout()
plt.savefig('figures/05_model_fit_validation.png', dpi=150, bbox_inches='tight')
print("✅ Saved: figures/05_model_fit_validation.png")
plt.close()

# ============================================================================
# PART 7: SAVE RESULTS
# ============================================================================

import json

results = {
    'fitted_parameters': {name: float(val) for name, val in zip(param_names, fitted_params)},
    'real_data': {
        'anxiety_change': float(target_anx_change),
        'confidence_change': float(target_conf_change),
        'anxiety_pre_mean': float(anxiety_pre_real.mean()),
        'anxiety_post_mean': float(anxiety_post_real.mean()),
        'confidence_pre_mean': float(confidence_pre_real.mean()),
        'confidence_post_mean': float(confidence_post_real.mean())
    },
    'model_predictions': {
        'anxiety_change': float(pred_anx_change),
        'confidence_change': float(pred_conf_change)
    },
    'optimization': {
        'final_loss': float(result.fun),
        'success': bool(result.success)
    }
}

with open('data/fitting_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("✅ Results saved to: data/fitting_results.json")

print("\n" + "=" * 70)
print("✅ PARAMETER FITTING COMPLETE!")
print("=" * 70)
print("\nNext step: Scenario Analysis (interventions)")
