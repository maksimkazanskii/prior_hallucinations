import pandas as pd
import matplotlib.pyplot as plt
import os
import json

# === Set matplotlib font sizes globally ===
plt.rcParams.update({
    'axes.titlesize': 26,
    'axes.labelsize': 22,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'legend.fontsize': 10,
    'figure.titlesize': 26,
})


def load_coverage_data(model, embedding, base_path):
    # Fixed path order: now uses embedding__model
    file_path = os.path.join(base_path, f"{embedding}__{model}", "coverage_accuracy_sweep.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file: {file_path}")
    return pd.read_csv(file_path, sep=",")


def load_model_threshold(model, summary_file):
    thresholds = pd.read_csv(summary_file)
    row = thresholds[thresholds["model_name"] == model]
    if row.empty:
        raise ValueError(f"Threshold not found for model: {model}")
    return float(row["accuracy"].values[0])


def plot_multiple_N(df, N_values):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["steelblue", "red", "orange"]

    for i, N in enumerate(N_values):
        subset = df[df["N"] == N]
        ax.scatter(
            subset["coverage"],
            subset["accuracy"],
            s=2,
            label=f"N={N}",
            color=colors[i % len(colors)]
        )

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs Coverage for Different N values")
    ax.set_ylim(bottom=0.6)
    ax.grid(True, linestyle=':', linewidth=0.8)
    fig.tight_layout()

    # Separate legend above the plot
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=len(N_values), frameon=False)
    return fig


def plot_single_N_with_fill(df, chosen_N, value_threshold, model, embedding, save_dir):
    subset = df[df["N"] == chosen_N]
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        subset["coverage"],
        subset["accuracy"],
        linestyle='-',
        linewidth=1,
        color='steelblue',
        label="Confidence Curve"
    )

    ax.fill_between(
        subset["coverage"],
        value_threshold,
        1.0,
        where=subset["coverage"] >= 0.1,
        interpolate=False,
        color='steelblue',
        alpha=0.25,
        label="Maximum Confidence Gain"
    )

    ax.fill_between(
        subset["coverage"],
        value_threshold,
        subset["accuracy"],
        where=(subset["coverage"] >= 0.1) & (subset["accuracy"] >= value_threshold),
        interpolate=False,
        color='steelblue',
        alpha=0.5,
        label="Confidence Gain"
    )

    ax.axvline(x=0.1, color='steelblue', linestyle='--', linewidth=0.5)
    ax.axhline(y=value_threshold, color='steelblue', linestyle='--', linewidth=0.5)

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy vs Coverage for N = {chosen_N}")
    ax.grid(True, linestyle=':', linewidth=0.8)
    ax.legend()
    fig.tight_layout()

    save_path = os.path.join(save_dir, f"{embedding}__{model}__N{chosen_N}_fill.png")
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved (fill): {save_path}")


# === Load config ===
with open("config/config.json", "r") as f:
    config = json.load(f)
base_dir = config["data_folder"]

# === Paths ===
coverage_dir = os.path.join(base_dir, "results", "coverage_accuracy")
summary_file = os.path.join(base_dir, "predictions", "summary.csv")

# === Target combinations (embedding, model) ===
embedding_model_list = [
    ("deit_tiny_patch16_224", "mobilenet_v2"),
    ("vit_base_patch16_224_dino", "shufflenet_v2_x1_0"),
    ("vit_small_patch14_dinov2.lvd142m", "resnet50")
]

# === Parameters ===
N_values = [1, 540, 750]
chosen_N = 1  # for single-N fill plot

# === Save dir ===
save_dir = "plots_saved"
os.makedirs(save_dir, exist_ok=True)

# === Main loop ===
for embedding, model in embedding_model_list:
    try:
        df = load_coverage_data(model, embedding, coverage_dir)
        value_threshold = load_model_threshold(model, summary_file)

        # Plot and save multiple-N scatter plot
        fig = plot_multiple_N(df, N_values=N_values)
        scatter_path = os.path.join(save_dir, f"{embedding}__{model}__scatter.png")
        fig.savefig(scatter_path, dpi=300)
        plt.close(fig)
        print(f"Saved (scatter): {scatter_path}")

        # Plot and save filled confidence curve for chosen_N
        plot_single_N_with_fill(df, chosen_N=chosen_N, value_threshold=value_threshold,
                                model=model, embedding=embedding, save_dir=save_dir)

    except Exception as e:
        print(f"Error for {embedding} + {model}: {e}")
