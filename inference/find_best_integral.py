import pandas as pd
import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.integrate import quad

# Load data
df = pd.read_csv(
    "/Users/maksimkazanskii2/Desktop/priora_data/results/coverage_accuracy/resnet50__mobilenet_v2/coverage_accuracy_sweep.csv",
    sep=","
)

# Ensure numeric types
df = df.astype({'N': int, 'L': float, 'coverage': float, 'accuracy': float})

# Collect results
results = []

# Loop through unique N values
for n_val in df['N'].unique():
    group = df[df['N'] == n_val]
    x = group['coverage'].values
    y = group['accuracy'].values

    # Sort by x
    sorted_idx = np.argsort(x)
    x = x[sorted_idx]
    y = y[sorted_idx]

    # Remove duplicates
    x_unique, idx_unique = np.unique(x, return_index=True)
    y_unique = y[idx_unique]

    # Skip if not enough unique points
    if len(x_unique) < 4:
        print(f"⚠️ Not enough unique x-points to interpolate for N = {n_val}")
        results.append({'N': n_val, 'integral': np.nan})
        continue

    try:
        spline = UnivariateSpline(x_unique, y_unique, s=1e-10)
        integral, _ = quad(spline, x_unique[0], x_unique[-1])
        print(f"✅ Integrated for N = {n_val}: {integral:.5f}")
        results.append({'N': n_val, 'integral': integral})
    except Exception as e:
        print(f"❌ Error for N = {n_val}: {e}")
        results.append({'N': n_val, 'integral': np.nan})

# Save
results_df = pd.DataFrame(results)
results_df.to_csv(
    "/Users/maksimkazanskii2/Desktop/priora_data/results/coverage_accuracy/resnet50__mobilenet_v2/integrals_by_N.csv",
    index=False
)