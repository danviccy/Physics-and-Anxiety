import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

print("=" * 70)
print("FIXED ODE MODEL - PROPERLY BOUNDED SYSTEM")
print("=" * 70)

def ode_system(y, t, params):
    """
    IMPROVED ODE SYSTEM - Uses logistic-style bounding
    to keep values naturally between 0 and 1
    """
    A, C, S = y
    alpha, epsilon, gamma, delta, sigma, rho = params
    
    # ANXIETY: increases with stress, decreases with confidence
    # Natural bound: keeps A between 0-1
    dA = alpha * S * (1 - A) - epsilon * C * A
    
    # CONFIDENCE: increases with success (1-A), decreases with anxiety
    # Natural bound: keeps C between 0-1
    dC = gamma * (1 - A) * (1 - C) - delta * A * C
    
    # STRESS: approaches sigma, recovery rate rho
    # Natural bound: keeps S between 0-1
    dS = sigma * (1 - S) - rho * S
    
    return [dA, dC, dS]

# Parameters (tuned for stability)
params = [0.15, 0.10, 0.20, 0.12, 0.20, 0.15]

# Initial conditions
y0 = [0.38, 0.91, 0.10]

# Time
t = np.linspace(0, 120, 1000)

print(f"Initial conditions: A={y0[0]}, C={y0[1]}, S={y0[2]}")
print("Solving ODE system...")

# Solve
sol = odeint(ode_system, y0, t, args=(params,))

A = sol[:,0]
C = sol[:,1]
S = sol[:,2]

print(f"✅ Solution complete!")
print(f"\nANXIETY: {A[0]:.3f} → {A[-1]:.3f} (change: {A[-1]-A[0]:+.3f})")
print(f"CONFIDENCE: {C[0]:.3f} → {C[-1]:.3f} (change: {C[-1]-C[0]:+.3f})")
print(f"STRESS: {S[0]:.3f} → {S[-1]:.3f} (change: {S[-1]-S[0]:+.3f})")

print(f"\nValue ranges:")
print(f"  Anxiety: min={A.min():.3f}, max={A.max():.3f}")
print(f"  Confidence: min={C.min():.3f}, max={C.max():.3f}")
print(f"  Stress: min={S.min():.3f}, max={S.max():.3f}")

# ============================================================================
# CREATE PLOTS
# ============================================================================

print("\nCreating plots...")

# Plot 1: ANXIETY
fig = plt.figure(figsize=(12, 5))
plt.plot(t, A, 'r-', linewidth=3, label='Anxiety')
plt.axhline(y=A[0], color='gray', linestyle='--', alpha=0.5, label=f'Initial: {A[0]:.3f}')
plt.axhline(y=A[-1], color='orange', linestyle='--', alpha=0.5, label=f'Final: {A[-1]:.3f}')
plt.fill_between(t, A, alpha=0.2, color='red')
plt.xlabel('Days into Semester', fontsize=12, fontweight='bold')
plt.ylabel('Anxiety Level', fontsize=12, fontweight='bold')
plt.title('Physics Anxiety Dynamics', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.ylim([0, 1])
plt.xlim([0, 120])
plt.tight_layout()
plt.savefig('figures/01_anxiety.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: figures/01_anxiety.png")

# Plot 2: CONFIDENCE
fig = plt.figure(figsize=(12, 5))
plt.plot(t, C, 'g-', linewidth=3, label='Confidence')
plt.axhline(y=C[0], color='gray', linestyle='--', alpha=0.5, label=f'Initial: {C[0]:.3f}')
plt.axhline(y=C[-1], color='orange', linestyle='--', alpha=0.5, label=f'Final: {C[-1]:.3f}')
plt.fill_between(t, C, alpha=0.2, color='green')
plt.xlabel('Days into Semester', fontsize=12, fontweight='bold')
plt.ylabel('Confidence Level', fontsize=12, fontweight='bold')
plt.title('Student Confidence Dynamics', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.ylim([0, 1])
plt.xlim([0, 120])
plt.tight_layout()
plt.savefig('figures/02_confidence.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: figures/02_confidence.png")

# Plot 3: STRESS
fig = plt.figure(figsize=(12, 5))
plt.plot(t, S, 'b-', linewidth=3, label='Stress')
plt.axhline(y=S[0], color='gray', linestyle='--', alpha=0.5, label=f'Initial: {S[0]:.3f}')
plt.axhline(y=S[-1], color='orange', linestyle='--', alpha=0.5, label=f'Final: {S[-1]:.3f}')
plt.fill_between(t, S, alpha=0.2, color='blue')
plt.xlabel('Days into Semester', fontsize=12, fontweight='bold')
plt.ylabel('Stress Level', fontsize=12, fontweight='bold')
plt.title('Academic Stress Dynamics', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.ylim([0, 1])
plt.xlim([0, 120])
plt.tight_layout()
plt.savefig('figures/03_stress.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: figures/03_stress.png")

# Plot 4: ALL THREE TOGETHER
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Anxiety
axes[0].plot(t, A, 'r-', linewidth=3)
axes[0].axhline(y=A[0], color='gray', linestyle='--', alpha=0.5)
axes[0].fill_between(t, A, alpha=0.2, color='red')
axes[0].set_ylabel('Anxiety', fontsize=12, fontweight='bold')
axes[0].set_title('Physics Anxiety System Dynamics Over Semester', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim([0, 1])
axes[0].set_xlim([0, 120])

# Confidence
axes[1].plot(t, C, 'g-', linewidth=3)
axes[1].axhline(y=C[0], color='gray', linestyle='--', alpha=0.5)
axes[1].fill_between(t, C, alpha=0.2, color='green')
axes[1].set_ylabel('Confidence', fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim([0, 1])
axes[1].set_xlim([0, 120])

# Stress
axes[2].plot(t, S, 'b-', linewidth=3)
axes[2].axhline(y=S[0], color='gray', linestyle='--', alpha=0.5)
axes[2].fill_between(t, S, alpha=0.2, color='blue')
axes[2].set_xlabel('Days into Semester', fontsize=12, fontweight='bold')
axes[2].set_ylabel('Stress', fontsize=12, fontweight='bold')
axes[2].grid(True, alpha=0.3)
axes[2].set_ylim([0, 1])
axes[2].set_xlim([0, 120])

plt.tight_layout()
plt.savefig('figures/04_all_together.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: figures/04_all_together.png")

# Save data
np.savez('data/ode_trajectories.npz', t=t, anxiety=A, confidence=C, stress=S)

print("\n" + "=" * 70)
print("✅ ALL DONE - PLOTS ARE NOW PROPERLY BOUNDED!")
print("=" * 70)
