"""Chapter 3: label-flipping attacks on classic classifiers (scikit-learn)."""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dpbook.common import mpl, save_json, savefig

RATES = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]
SEEDS = [0, 1, 2, 3, 4]


def models(seed):
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "SVM-RBF": make_pipeline(StandardScaler(), SVC()),
        "kNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
    }


def flip_random(y, rate, n_classes, rng):
    """Flip a random fraction of labels to a different random class."""
    y = y.copy()
    idx = rng.choice(len(y), int(round(rate * len(y))), replace=False)
    shift = rng.integers(1, n_classes, size=len(idx))
    y[idx] = (y[idx] + shift) % n_classes
    return y, idx


def flip_confident(x, y, rate, n_classes, rng):
    """Greedy attack: flip the points a surrogate model is most sure about,
    giving each the class the surrogate ranks second.  Those points sit far
    from the decision boundary, so a flipped label pulls the boundary hardest."""
    sur = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(x, y)
    p = sur.predict_proba(x)
    conf = p[np.arange(len(y)), y]
    n = int(round(rate * len(y)))
    idx = np.argsort(-conf)[:n]
    y = y.copy()
    second = np.argsort(-p, axis=1)[:, 1]
    y[idx] = np.where(second[idx] == y[idx], np.argsort(-p, axis=1)[idx, 0], second[idx])
    return y, idx


def run_dataset(name, x, y):
    n_classes = len(np.unique(y))
    out = {}
    for strategy in ["random", "confident"]:
        for mname in models(0):
            accs = np.zeros((len(SEEDS), len(RATES)))
            for si, seed in enumerate(SEEDS):
                xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
                rng = np.random.default_rng(seed)
                for ri, rate in enumerate(RATES):
                    if strategy == "random":
                        yp, _ = flip_random(ytr, rate, n_classes, rng)
                    else:
                        yp, _ = flip_confident(xtr, ytr, rate, n_classes, rng)
                    m = models(seed)[mname].fit(xtr, yp)
                    accs[si, ri] = m.score(xte, yte)
            out[f"{strategy}|{mname}"] = {"mean": accs.mean(0).round(4).tolist(),
                                          "std": accs.std(0).round(4).tolist()}
            print(name, strategy, mname, accs.mean(0).round(3))
    return out


def targeted_pair(x, y, source=3, target=8, rates=(0, .1, .25, .5, .75)):
    """Targeted flipping on digits: relabel part of class `source` as `target`."""
    res = []
    for seed in SEEDS:
        xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
        for r in rates:
            yp = ytr.copy()
            src = np.where(ytr == source)[0]
            rng = np.random.default_rng(seed)
            idx = rng.choice(src, int(round(r * len(src))), replace=False)
            yp[idx] = target
            m = models(seed)["SVM-RBF"].fit(xtr, yp)
            pred = m.predict(xte)
            res.append({"seed": seed, "rate_of_source": r, "n_flipped": int(len(idx)),
                        "share_of_train": round(len(idx) / len(ytr), 4),
                        "overall_acc": float((pred == yte).mean()),
                        "source_recall": float((pred[yte == source] == source).mean()),
                        "source_to_target": float((pred[yte == source] == target).mean())})
    agg = {}
    for r in rates:
        rows = [d for d in res if d["rate_of_source"] == r]
        agg[str(r)] = {k: round(float(np.mean([d[k] for d in rows])), 4)
                       for k in ["share_of_train", "overall_acc", "source_recall", "source_to_target"]}
    print(agg)
    return agg


if __name__ == "__main__":
    plt = mpl()
    bc = load_breast_cancer(); dg = load_digits()
    results = {"rates": RATES, "seeds": SEEDS,
               "breast_cancer": run_dataset("breast_cancer", bc.data, bc.target),
               "digits": run_dataset("digits", dg.data, dg.target)}
    results["digits_targeted_3_to_8"] = targeted_pair(dg.data, dg.target)
    save_json(results, "ch03_label_flipping.json")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for r, ds in enumerate(["breast_cancer", "digits"]):
        for c, strat in enumerate(["random", "confident"]):
            ax = axes[r, c]
            for mname in models(0):
                d = results[ds][f"{strat}|{mname}"]
                ax.errorbar(np.array(RATES) * 100, d["mean"], yerr=d["std"], marker="o", ms=4, capsize=2, label=mname)
            ax.set_title(f"{ds.replace('_', ' ')} - {strat} flipping", fontsize=10)
            ax.set_ylabel("test accuracy")
            if r == 1:
                ax.set_xlabel("flipped labels in training set (%)")
    axes[0, 0].legend(fontsize=8)
    savefig(fig, "fig3_1_label_flipping_curves")
    plt.close(fig)

    t = results["digits_targeted_3_to_8"]
    rs = [float(k) for k in t]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(np.array(rs) * 100, [t[k]["overall_acc"] for k in t], "o-", label="overall accuracy")
    ax.plot(np.array(rs) * 100, [t[k]["source_recall"] for k in t], "s-", label="recall of digit 3")
    ax.plot(np.array(rs) * 100, [t[k]["source_to_target"] for k in t], "^-", label="3 predicted as 8")
    ax.set_xlabel("share of class-3 training images relabelled as 8 (%)"); ax.set_ylabel("rate")
    ax.legend(fontsize=8)
    savefig(fig, "fig3_2_targeted_flip")
    plt.close(fig)
