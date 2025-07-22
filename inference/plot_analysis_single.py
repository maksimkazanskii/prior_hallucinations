import pandas as pd
import matplotlib.pyplot as plt

# Load the data from a TSV file
df = pd.read_csv("/Users/maksimkazanskii2/Desktop/priora_data/results/coverage_accuracy/resnet50__mobilenet_v2/coverage_accuracy_sweep.csv", sep=",")


def plot_multiple_N(df, N_values):
    plt.figure(figsize=(10, 6))
    for N in N_values:
        subset = df[df["N"] == N]
        plt.plot(subset["coverage"], subset["accuracy"], marker='o', label=f"N={N}")
    plt.xlabel("Coverage")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Coverage for Different N values")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_single_N_with_fill(df, chosen_N):
    subset = df[df["N"] == chosen_N]

    plt.figure(figsize=(10, 6))
    plt.plot(subset["coverage"], subset["accuracy"], marker='o', label=f"N={chosen_N}", color='blue')

    # Fill from y=0.06 to the accuracy line (solid)
    plt.fill_between(subset["coverage"], 0.06, subset["accuracy"], where=subset["accuracy"] > 0.06,
                     interpolate=True, color='blue', alpha=0.4, label='0.06 to line')

    # Fill from y=0.06 to y=1.0 (semi-transparent)
    plt.axhspan(0.06, 1.0, color='blue', alpha=0.1, label='0.06 to 1 (semi-solid)')

    plt.xlabel("Coverage")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy vs Coverage for N = {chosen_N}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# Run both plots
plot_multiple_N(df, N_values=[5, 40, 85])
plot_single_N_with_fill(df, chosen_N=5)
