"""Chapters 1-2: concept diagrams (ML pipeline attack surface, taxonomy) and a
look at the two image datasets used in the book."""
import numpy as np
from matplotlib.patches import FancyBboxPatch

from dpbook.common import FASHION_CLASSES, load_images, mpl, savefig, save_json


def box(ax, x, y, w, h, text, color, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333333", lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))


def pipeline_figure(plt):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis("off")
    stages = ["Data sources\n(web, users,\nsensors, vendors)", "Collection &\nlabelling",
              "Pre-processing\n& curation", "Training /\nfine-tuning", "Deployed\nmodel"]
    xs = [0.2, 2.4, 4.6, 6.8, 9.0]
    for x, s in zip(xs, stages):
        box(ax, x, 1.9, 1.8, 1.2, s, "#dfeaf7")
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, a + 1.8, 2.5, b, 2.5)
    attacks = ["Inject poisoned\nweb pages / samples", "Flip or corrupt\nlabels",
               "Plant clean-label\npoisons", "Malicious clients\n(federated learning)", "Trigger the\nbackdoor at test time"]
    for x, s in zip(xs, attacks):
        box(ax, x, 0.15, 1.8, 1.0, s, "#f9d9d4", fs=8.5)
        arrow(ax, x + 0.9, 1.15, x + 0.9, 1.9)
    ax.text(5.5, 3.45, "Machine-learning pipeline (top) and where a poisoning attacker can act (bottom)",
            ha="center", fontsize=10, weight="bold")
    savefig(fig, "fig1_1_pipeline_attack_surface")
    plt.close(fig)


def taxonomy_figure(plt):
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.4); ax.axis("off")
    box(ax, 4.0, 4.5, 3.0, 0.7, "Data poisoning threat model", "#cfe3cf", fs=10)
    cols = [("Goal", ["Availability\n(indiscriminate)", "Targeted\n(one input)", "Backdoor\n(trigger)", "Subpopulation"]),
            ("Knowledge", ["White-box", "Grey-box\n(surrogate)", "Black-box"]),
            ("Capability", ["Label flipping", "Clean-label\ninjection", "Dirty-label\ninjection", "Model poisoning\n(FL updates)"]),
            ("Stage", ["Pre-training\n(web data)", "Fine-tuning /\ninstruction tuning", "Federated\nrounds", "Retrieval corpus\n(RAG)"])]
    xs = [0.2, 2.95, 5.7, 8.45]
    for (title, items), x in zip(cols, xs):
        box(ax, x, 3.5, 2.4, 0.6, title, "#dfeaf7", fs=10)
        arrow(ax, 5.5, 4.5, x + 1.2, 4.1)
        for i, it in enumerate(items):
            box(ax, x + 0.15, 2.6 - i * 0.85, 2.1, 0.7, it, "#f6f1dc", fs=8.5)
    savefig(fig, "fig2_1_taxonomy")
    plt.close(fig)


def dataset_figure(plt):
    stats = {}
    fig, axes = plt.subplots(2, 10, figsize=(11, 2.6))
    for r, name in enumerate(["mnist", "fashion"]):
        x, y, xt, yt = load_images(name)
        stats[name] = {"train": int(len(y)), "test": int(len(yt)),
                       "per_class_train": np.bincount(y).tolist()}
        for c in range(10):
            i = int(np.where(y == c)[0][0])
            axes[r, c].imshow(x[i], cmap="gray"); axes[r, c].axis("off")
            axes[r, c].set_title(str(c) if name == "mnist" else FASHION_CLASSES[c], fontsize=7)
    savefig(fig, "fig2_2_datasets")
    plt.close(fig)
    save_json(stats, "ch02_datasets.json")
    print(stats)


if __name__ == "__main__":
    plt = mpl()
    pipeline_figure(plt)
    taxonomy_figure(plt)
    dataset_figure(plt)
