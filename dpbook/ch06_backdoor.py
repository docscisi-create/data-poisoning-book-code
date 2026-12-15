"""Chapter 6: backdoor (trojan) attacks on an MNIST CNN: BadNets patch trigger
at several poisoning rates, and a blended (noise) trigger."""
import numpy as np

from dpbook.common import (add_blend, add_patch, backdoor_metrics, blend_pattern, load_images,
                           make_cnn, mpl, poison_backdoor, save_json, savefig, set_seed, train_model)

TARGET = 0
RATES = [0.0, 0.0005, 0.001, 0.005, 0.01, 0.05]
SEEDS = [0, 1, 2]
EPOCHS = 3


def run(x, y, xt, yt, trigger, rates, seeds):
    rows = []
    for rate in rates:
        for seed in seeds:
            set_seed(seed)
            xp, yp, idx = poison_backdoor(x, y, rate, TARGET, trigger, seed=seed)
            m = train_model(make_cnn(), xp, yp, epochs=EPOCHS, seed=seed)
            clean, asr = backdoor_metrics(m, xt, yt, trigger, TARGET)
            rows.append({"rate": rate, "seed": seed, "n_poison": int(len(idx)), "clean_acc": clean, "asr": asr})
            print(rows[-1], flush=True)
    return rows


def agg(rows, rates):
    out = {}
    for r in rates:
        s = [d for d in rows if d["rate"] == r]
        out[str(r)] = {"n_poison": s[0]["n_poison"],
                       "clean_mean": round(float(np.mean([d["clean_acc"] for d in s])), 4),
                       "clean_std": round(float(np.std([d["clean_acc"] for d in s])), 4),
                       "asr_mean": round(float(np.mean([d["asr"] for d in s])), 4),
                       "asr_std": round(float(np.std([d["asr"] for d in s])), 4)}
    return out


if __name__ == "__main__":
    plt = mpl()
    x, y, xt, yt = load_images("mnist")
    patch = lambda a: add_patch(a, size=3)
    pat = blend_pattern()
    blend = lambda a: add_blend(a, pat, alpha=0.15)
    rows_patch = run(x, y, xt, yt, patch, RATES, SEEDS)
    rows_blend = run(x, y, xt, yt, blend, [0.001, 0.005, 0.01, 0.05], SEEDS)
    out = {"target": TARGET, "epochs": EPOCHS, "seeds": SEEDS,
           "badnets_patch": agg(rows_patch, RATES),
           "blended_noise_alpha0.15": agg(rows_blend, [0.001, 0.005, 0.01, 0.05]),
           "rows_patch": rows_patch, "rows_blend": rows_blend}
    save_json(out, "ch06_backdoor.json")

    fig, axes = plt.subplots(1, 4, figsize=(8, 2.3))
    i = 7
    for ax, img, t in zip(axes, [x[i], patch(x[i:i + 1])[0], pat, blend(x[i:i + 1])[0]],
                          ["clean image", "BadNets 3x3 patch", "noise pattern", "blended (alpha=0.15)"]):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255); ax.set_title(t, fontsize=8); ax.axis("off")
    savefig(fig, "fig6_1_triggers")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name, key, rates in [("BadNets patch", "badnets_patch", RATES[1:]),
                             ("blended noise", "blended_noise_alpha0.15", [0.001, 0.005, 0.01, 0.05])]:
        d = out[key]
        ax.errorbar(np.array(rates) * 100, [d[str(r)]["asr_mean"] for r in rates],
                    yerr=[d[str(r)]["asr_std"] for r in rates], marker="o", capsize=3, label=f"ASR - {name}")
        ax.plot(np.array(rates) * 100, [d[str(r)]["clean_mean"] for r in rates], "--", marker="s",
                label=f"clean accuracy - {name}")
    ax.set_xscale("log"); ax.set_xlabel("poisoned training images (%) - log scale"); ax.set_ylabel("rate")
    ax.legend(fontsize=7)
    savefig(fig, "fig6_2_backdoor_rates")
    plt.close(fig)
