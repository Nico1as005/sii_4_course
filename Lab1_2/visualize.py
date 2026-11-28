
import json
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from train import (DEVICE, RUN, FashionDataset, build_model, eval_tf, load_data,
                   make_loader, predict)


def show(ds, idxs, probs, y, classes, title, fname):
    if len(idxs) == 0:
        return

    fig, axes = plt.subplots(
        int(np.ceil(len(idxs) / 6)), 6,
        figsize=(13, 2.9 * np.ceil(len(idxs) / 6)),
        squeeze=False
    )

    for ax in axes.ravel():
        ax.axis("off")

    for ax, i in zip(axes.ravel(), idxs):
        pred = probs[i].argmax()
        img = (ds[i][0] * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0)
        ax.imshow(img)
        ax.set_title(
            f"T: {classes[y[i]][:16]}\nP: {classes[pred][:16]} ({probs[i][pred]:.2f})",
            fontsize=8,
            color="green" if pred == y[i] else "red"
        )

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    plt.close(fig)


def main():
    ckpt = torch.load(f"{RUN}_best.pt", map_location=DEVICE, weights_only=False)
    classes = ckpt["classes"]

    model = build_model(ckpt["model"], len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    part, _ = load_data()
    ds = FashionDataset(part["test"], classes, eval_tf)

    probs, y = predict(model, make_loader(part["test"], classes, eval_tf))

    pred, conf = probs.argmax(1), probs.max(1)
    nll = -np.log(probs[np.arange(len(y)), y] + 1e-9)
    err = pred != y

    print(
        f"loss {nll.mean():.3f}, "
        f"доля loss от ошибок {nll[err].sum() / nll.sum():.0%}, "
        f"средняя уверенность на ошибках {conf[err].mean():.2f}"
        if err.any()
        else f"loss {nll.mean():.3f}, ошибок нет"
    )

    h = json.load(open(f"{RUN}_history.json", encoding="utf-8"))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    ax[0].plot([r["train_loss"] for r in h], label="train")
    ax[0].plot([r["val_loss"] for r in h], label="val")
    ax[0].set_title("Loss")

    ax[1].plot([r["val_acc"] for r in h], label="val acc")
    ax[1].plot([r["val_f1"] for r in h], label="val macro-F1")
    ax[1].set_title("Metrics")

    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=.3)

    fig.tight_layout()
    fig.savefig(f"{RUN}_curves.png", dpi=120)
    plt.close(fig)

    cm = confusion_matrix(y, pred, labels=np.arange(len(classes)), normalize="true")

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=8)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im)

    fig.tight_layout()
    fig.savefig(f"{RUN}_confusion.png", dpi=120)
    plt.close(fig)

    rng = np.random.default_rng(0)

    show(
        ds,
        rng.choice(len(ds), min(24, len(ds)), replace=False),
        probs, y, classes,
        "Test predictions (green - correct, red - wrong)",
        f"{RUN}_examples.png"
    )

    wrong = np.where(pred != y)[0]

    show(
        ds,
        wrong[np.argsort(-conf[wrong])][:18],
        probs, y, classes,
        "Most confident errors",
        f"{RUN}_errors.png"
    )

    print("Графики сохранены в текущей папке")


if __name__ == "__main__":
    main()
