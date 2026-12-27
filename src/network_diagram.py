"""Render the real dense PyTorch network as neuron nodes and weighted connections."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def draw_network_architecture(feature_names, class_names, hidden_sizes=(128, 64)):
    """Draw every neuron in each Linear layer and every dense inter-layer connection."""
    labels = [str(x) for x in feature_names]
    outputs = [str(x) for x in class_names]
    sizes = [len(labels), *[int(x) for x in hidden_sizes], len(outputs)]
    if any(size < 1 for size in sizes):
        raise ValueError("Every network layer must contain at least one neuron.")

    x_positions = np.arange(len(sizes), dtype=float)
    layer_y = [
        np.linspace(0.96, 0.04, size) if size > 1 else np.array([0.5])
        for size in sizes
    ]
    fig, ax = plt.subplots(figsize=(16, 10))
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")

    # Every pair of adjacent Linear layers is fully connected.
    for layer_idx in range(len(sizes) - 1):
        left = np.column_stack((
            np.full(sizes[layer_idx], x_positions[layer_idx]),
            layer_y[layer_idx],
        ))
        right = np.column_stack((
            np.full(sizes[layer_idx + 1], x_positions[layer_idx + 1]),
            layer_y[layer_idx + 1],
        ))
        segments = [
            (left[i], right[j])
            for i in range(len(left))
            for j in range(len(right))
        ]
        ax.add_collection(LineCollection(
            segments, colors="#94A3B8", linewidths=0.35, alpha=0.10, zorder=1
        ))

    layer_colors = ["#2563EB", "#7C3AED", "#9333EA", "#059669"]
    for idx, (x, ys, count) in enumerate(zip(x_positions, layer_y, sizes)):
        color = layer_colors[min(idx, len(layer_colors) - 1)]
        ax.scatter(
            np.full(count, x), ys, s=23 if count > 80 else 48,
            c=color, edgecolors="white", linewidths=0.35, zorder=3
        )

    titles = ["INPUT LAYER"] + [
        f"HIDDEN LAYER {i + 1}" for i in range(len(hidden_sizes))
    ] + ["OUTPUT LAYER"]
    for idx, (x, title, count) in enumerate(zip(x_positions, titles, sizes)):
        ax.text(
            x, 1.045, f"{title}\n{count:,} neurons",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
            color="#0F172A"
        )
        ax.text(
            x, -0.055,
            "Input features" if idx == 0 else (
                "Crop classes" if idx == len(sizes) - 1 else "Dense layer"
            ),
            ha="center", va="top", fontsize=9, color="#475569"
        )

    # Label each input and output neuron; hidden layers show every neuron.
    for y, label in zip(layer_y[0], labels):
        ax.annotate(
            label, (x_positions[0], y), xytext=(-13, 0),
            textcoords="offset points", ha="right", va="center",
            fontsize=7, color="#1E3A8A"
        )
    for y, label in zip(layer_y[-1], outputs):
        ax.annotate(
            label, (x_positions[-1], y), xytext=(13, 0),
            textcoords="offset points", ha="left", va="center",
            fontsize=8, color="#065F46"
        )

    ax.set_xlim(-0.9, len(sizes) - 1 + 0.9)
    ax.set_ylim(-0.13, 1.17)
    ax.axis("off")
    fig.suptitle(
        "PyTorch Multilayer Perceptron — Fully Connected Architecture",
        fontsize=15, fontweight="bold", color="#0F172A", y=0.99
    )
    fig.text(
        0.5, 0.015,
        "Each circle is one neuron. Each line is a trainable connection between adjacent Linear layers. "
        "Hidden blocks also apply ReLU, BatchNorm and Dropout.",
        ha="center", fontsize=9, color="#475569"
    )
    fig.tight_layout(rect=[0.04, 0.05, 0.96, 0.94])
    return fig
