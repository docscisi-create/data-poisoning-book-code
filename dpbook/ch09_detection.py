"""Chapter 9: detecting poisoned data.
 (a) backdoor detection with spectral signatures and activation clustering;
 (b) label sanitisation against flipped labels (k-NN relabelling and
     out-of-fold filtering)."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dpbook.ch03_label_flipping import flip_confident, flip_random
from dpbook.common import (add_patch, backdoor_metrics, features, load_images, make_cnn, mpl,
                           poison_backdoor, save_json, savefig, set_seed, train_model)

TARGET = 0


def spectral_scores(F):
    """Spectral signature (Tran et al., 2018): squared projection of the centred
    representations on their top right-singular vector."""
    C = F - F.mean(0)
    _, _, vt = np.linalg.svd(C, full_matrices=False)
    return (C @ vt[0]) ** 2


def activation_clustering(F, n_dims=10, seed=0):
    """Activation clustering (Chen et al., 2019): reduce to 10 dims, split into
    two clusters, return the members of the smaller cluster and its share."""
    Z = PCA(n_dims, random_state=seed).fit_transform(F - F.mean(0))
    lab = KMeans(2, n_init=10, random_state=seed).fit_predict(Z)
    small = int(np.argmin(np.bincount(lab)))
    return lab == small, float((lab == small).mean())


def backdoor_detection(plt):
    x, y, xt, yt = load_images("mnist")
    trig = lambda a: add_patch(a)
    out, keep_for_fig = {}, None
    for rate in [0.0, 0.005, 0.01, 0.05]:
        for seed in [0, 1, 2]:
            set_seed(seed)
            xp, yp, idx = poison_backdoor(x, y, rate, TARGET, trig, seed=seed)
            is_p = np.zeros(len(yp), bool); is_p[idx] = True
            m = train_model(make_cnn(), xp, yp, epochs=3, seed=seed)
            clean0, asr0 = backdoor_metrics(m, xt, yt, trig, TARGET)
            F = features(m, xp)
            # --- activation clustering on every class
            ac_flag = np.zeros(len(yp), bool)
            shares = {}
            for c in range(10):
                ids = np.where(yp == c)[0]
                small, share = activation_clustering(F[ids], seed=seed)
                shares[c] = round(share, 4)
                if share < 0.35:                       # small, separate cluster -> suspicious class
                    ac_flag[ids[small]] = True
            # --- spectral signature on the target class
            ids = np.where(yp == TARGET)[0]
            sc = spectral_scores(F[ids])
            n_rm = int(1.5 * is_p.sum()) if is_p.sum() else int(0.05 * len(ids))
            ss_flag = np.zeros(len(yp), bool)
            ss_flag[ids[np.argsort(-sc)[:n_rm]]] = True
            row = {"clean_acc": clean0, "asr": asr0, "ac_class_shares": shares}
            for name, fl in [("ac", ac_flag), ("ss", ss_flag)]:
                tp = int((fl & is_p).sum())
                row[f"{name}_flagged"] = int(fl.sum())
                row[f"{name}_recall"] = tp / max(1, is_p.sum()) if is_p.sum() else None
                row[f"{name}_precision"] = tp / max(1, fl.sum()) if is_p.sum() else None
                m2 = train_model(make_cnn(), xp[~fl], yp[~fl], epochs=3, seed=seed)
                row[f"{name}_clean_after"], row[f"{name}_asr_after"] = backdoor_metrics(m2, xt, yt, trig, TARGET)
            if is_p.sum():
                row["ss_auc"] = float(roc_auc_score(is_p[ids], sc))
            out.setdefault(str(rate), []).append(row)
            print(rate, seed, {k: v for k, v in row.items() if k != "ac_class_shares"}, flush=True)
            if rate == 0.01 and seed == 0:
                Z = PCA(2, random_state=0).fit_transform(F[ids] - F[ids].mean(0))
                keep_for_fig = (sc, is_p[ids], Z)
    summary = {}
    for rate, rows in out.items():
        summary[rate] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                         for k in rows[0] if k != "ac_class_shares" and rows[0][k] is not None}
    sc, lab, Z = keep_for_fig
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.linspace(0, np.percentile(sc, 99.5), 60)
    axes[0].hist(sc[~lab], bins=bins, alpha=0.7, label="clean images of class 0")
    axes[0].hist(sc[lab], bins=bins, alpha=0.7, label="poisoned images (trigger, relabelled 0)")
    axes[0].set_yscale("log"); axes[0].set_xlabel("spectral score"); axes[0].legend(fontsize=8)
    axes[0].set_title("Spectral signature scores (1% BadNets)", fontsize=10)
    axes[1].scatter(Z[~lab, 0], Z[~lab, 1], s=3, alpha=0.4, label="clean")
    axes[1].scatter(Z[lab, 0], Z[lab, 1], s=3, alpha=0.6, label="poisoned")
    axes[1].set_title("Penultimate-layer features of class 0 (PCA)", fontsize=10); axes[1].legend(fontsize=8)
    savefig(fig, "fig9_1_backdoor_detection")
    plt.close(fig)
    return {"per_seed": out, "mean": summary}


def knn_relabel(X, y, k=10, eta=0.5):
    """Label sanitisation (Paudice et al.): relabel a point to the majority label of
    its k nearest neighbours when at least eta of them agree on another label."""
    Xs = StandardScaler().fit_transform(X)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xs).kneighbors(Xs, return_distance=False)[:, 1:]
    y2 = y.copy()
    for i, r in enumerate(nn):
        cnt = np.bincount(y[r], minlength=y.max() + 1)
        if cnt.argmax() != y[i] and cnt.max() >= eta * k:
            y2[i] = cnt.argmax()
    return y2


def oof_filter(X, y, thr=0.2, seed=0):
    """Out-of-fold filtering: drop points whose given label gets low probability
    from a model that never saw them during training (a simple confident-learning rule)."""
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, y, cv=5,
                          method="predict_proba")
    return p[np.arange(len(y)), y] >= thr


def label_sanitization():
    d = load_digits()
    res = {}
    for strat in ["random", "confident"]:
        rows = []
        for seed in [0, 1, 2, 3, 4]:
            xtr, xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.3, stratify=d.target, random_state=seed)
            rng = np.random.default_rng(seed)
            yp, idx = (flip_random(ytr, 0.2, 10, rng) if strat == "random" else flip_confident(xtr, ytr, 0.2, 10, rng))
            flipped = yp != ytr
            y_knn = knn_relabel(xtr, yp)
            keep = oof_filter(xtr, yp, seed=seed)
            r = {"knn_fixed": float((y_knn[flipped] == ytr[flipped]).mean()),
                 "knn_broken": float((y_knn[~flipped] != ytr[~flipped]).mean()),
                 "oof_removed_flipped": float((~keep[flipped]).mean()),
                 "oof_removed_clean": float((~keep[~flipped]).mean())}
            for mname, mk in [("LogReg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                              ("SVM-RBF", lambda: make_pipeline(StandardScaler(), SVC()))]:
                r[f"{mname}|clean"] = mk().fit(xtr, ytr).score(xte, yte)
                r[f"{mname}|poisoned"] = mk().fit(xtr, yp).score(xte, yte)
                r[f"{mname}|knn"] = mk().fit(xtr, y_knn).score(xte, yte)
                r[f"{mname}|oof"] = mk().fit(xtr[keep], yp[keep]).score(xte, yte)
            rows.append(r)
        res[strat] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
        print(strat, res[strat])
    return res


if __name__ == "__main__":
    plt = mpl()
    out = {"label_sanitization_digits_20pct": label_sanitization()}
    out["backdoor_detection_mnist"] = backdoor_detection(plt)
    save_json(out, "ch09_detection.json")
