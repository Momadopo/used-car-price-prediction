"""The figures used in the README."""
import matplotlib.pyplot as plt
import numpy as np

from .data import LABELS

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"

STYLE = {
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c2c2c2",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 14, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
    "figure.facecolor": "white",
}


def price_distribution(cars, limits):
    """Histogram of prices with the two band limits."""
    prices = cars["selling_price"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4))
        bins = np.geomspace(prices.min(), prices.max(), 40)
        counts, _, _ = ax.hist(prices, bins=bins, color=BLUE, edgecolor="white")
        ax.set_ylim(0, counts.max() * 1.15)
        edges = [prices.min(), *limits, prices.max()]
        for limit in limits:
            ax.axvline(limit, color=INK, linewidth=1, linestyle="--")
        for label, left, right in zip(LABELS, edges, edges[1:]):
            ax.text(np.sqrt(left * right), counts.max() * 1.07, label, ha="center",
                    fontsize=10, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        ax.set_xscale("log")
        ax.set_xticks([50_000, 300_000, 550_000, 2_000_000, 10_000_000],
                      labels=["50k", "300k", "550k", "2M", "10M"])
        ax.minorticks_off()
        ax.grid(axis="y")
        ax.set(title="Most cars are cheap, a few are very expensive",
               xlabel="Selling price (log scale)", ylabel="Cars")
        fig.tight_layout()
    return fig


def model_comparison(results):
    """Cross-validation accuracy of each classifier, with one standard deviation."""
    names = sorted(results, key=lambda name: results[name]["cv_accuracy"])
    scores = [results[name]["cv_accuracy"] for name in names]
    spread = [results[name]["cv_std"] for name in names]
    colors = ["#c2c2c2" if name.startswith("Baseline") else BLUE for name in names]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.barh(names, scores, xerr=spread, height=0.55, color=colors,
                error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 3})
        for row, (score, error) in enumerate(zip(scores, spread)):
            ax.text(score + error + 0.012, row, f"{score:.1%}", va="center")
        ax.set_xlim(0, 0.75)
        ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.grid(axis="x")
        ax.set(title="Both SVMs beat the other models", xlabel="Cross-validation accuracy (line = ±1 std)")
        fig.tight_layout()
    return fig


def confusion(matrix, model_name):
    """Confusion matrix: rows are the real band, columns the predicted band."""
    matrix = np.asarray(matrix)
    share = matrix / matrix.sum(axis=1, keepdims=True)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 4.6))
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, f"{value}\n{share[row, col]:.0%}", ha="center", va="center",
                    color="white" if share[row, col] > 0.55 else INK)
        ax.set_xticks(range(3), labels=LABELS)
        ax.set_yticks(range(3), labels=LABELS)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set(title=f"Mid-range is the hardest band\n{model_name}, test set",
               xlabel="Predicted band", ylabel="Real band")
        fig.tight_layout()
    return fig


def actual_vs_predicted(actual, predicted):
    """Real price against estimated price for the test cars."""
    limits = [min(actual.min(), predicted.min()) * 0.9, max(actual.max(), predicted.max()) * 1.1]
    ticks, names = [50_000, 200_000, 1_000_000, 5_000_000], ["50k", "200k", "1M", "5M"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(actual, predicted, s=16, color=BLUE, alpha=0.35, linewidths=0)
        ax.plot(limits, limits, color=INK, linewidth=1, linestyle="--")
        ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
        ax.set_xticks(ticks, labels=names)
        ax.set_yticks(ticks, labels=names)
        ax.minorticks_off()
        ax.grid()
        ax.set(title="Estimated price against real price\n(dashed line = perfect estimate)",
               xlabel="Real price", ylabel="Estimated price")
        fig.tight_layout()
    return fig


def save_all(plots, folder):
    """Save each figure as a PNG file."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, fig in plots.items():
        fig.savefig(folder / f"{name}.png", dpi=150)
        plt.close(fig)
