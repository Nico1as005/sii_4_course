import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = r"D:\datasets\fashion\data"
MODEL = "resnet"
EXPERIMENT = "augmentation"
RUN = f"{MODEL}_{EXPERIMENT}"
EPOCHS, BATCH, LR, WD, WORKERS = 60, 128, 1e-3, 1e-2, 4
PATIENCE = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

norm = [
    T.ToTensor(),
    T.Normalize((0.5,) * 3, (0.5,) * 3)
]

train_tf = T.Compose([
    T.RandomApply([
        T.RandomAffine(
            degrees=15,
            shear=10,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1)
        )
    ], p=0.7),

    T.RandomApply([
        T.ColorJitter(brightness=(0.5, 1.0))
    ], p=0.5),

    T.RandomApply([
        T.GaussianBlur(
            kernel_size=3,
            sigma=(0.1, 1.5)
        )
    ], p=0.3),

    T.RandomResizedCrop(
        size=224,
        scale=(0.8, 1.0),
        ratio=(0.9, 1.1)
    ),

    *norm
])
eval_tf = T.Compose(norm)


class FashionDataset(Dataset):
    def __init__(self, df, classes, tf):
        self.paths = [f"{ROOT}\\{p}" for p in df["rel"]]
        self.labels = df["articleType"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), int(self.labels[i])


def load_data():
    df = pd.read_csv(f"{ROOT}\\splits.csv")
    classes = sorted(df["articleType"].unique())
    part = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    return part, classes


def make_loader(df, classes, tf, shuffle=False):
    return DataLoader(FashionDataset(df, classes, tf), BATCH, shuffle=shuffle, drop_last=shuffle,
                      num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)


def conv_bn(c_in, c_out, stride=1):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class SimpleCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        w, layers, c = (32, 64, 128, 256), [], 3
        for o in w:
            layers += [conv_bn(c, o), conv_bn(o, o), nn.MaxPool2d(2)]
            c = o
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Dropout(0.3), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1, self.conv2 = conv_bn(c_in, c_out, stride), nn.Sequential(
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.skip = nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return torch.relu(self.conv2(self.conv1(x)) + self.skip(x))


class ResNetSmall(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        layers, c = [conv_bn(3, 32, 2)], 32
        for o, s in ((32, 1), (64, 2), (128, 2), (256, 2)):
            layers += [Block(c, o, s), Block(o, o, 1)]
            c = o
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Dropout(0.3), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.net(x)


def build_model(name, n_classes):
    return (ResNetSmall if name == "resnet" else SimpleCNN)(n_classes).to(DEVICE)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(DEVICE)).float(), 1).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def metrics(y, probs):
    p = probs.argmax(1)
    return {"accuracy": accuracy_score(y, p),
            "balanced_acc": balanced_accuracy_score(y, p),
            "precision": precision_score(y, p, average="macro", zero_division=0),
            "recall": recall_score(y, p, average="macro", zero_division=0),
            "f1": f1_score(y, p, average="macro"),
            "roc_auc": roc_auc_score(y, probs, multi_class="ovr", average="macro",
                                     labels=np.arange(probs.shape[1]))}


def main():
    torch.manual_seed(42)
    part, classes = load_data()
    train_dl = make_loader(part["train"], classes, train_tf, shuffle=True)
    val_dl = make_loader(part["val"], classes, eval_tf)
    test_dl = make_loader(part["test"], classes, eval_tf)

    model = build_model(MODEL, len(classes))
    counts = part["train"]["articleType"].value_counts().reindex(classes).to_numpy()
    w = 1 / np.sqrt(counts)                                   # мягкая компенсация дисбаланса
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32).to(DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    history, best_f1, bad = [], 0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = criterion(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            loss_sum, n = loss_sum + loss.item() * len(y), n + len(y)

        probs, y_val = predict(model, val_dl)
        val_loss = criterion(torch.tensor(np.log(probs + 1e-9)).to(DEVICE),
                             torch.tensor(y_val).to(DEVICE)).item()
        m = metrics(y_val, probs)
        history.append({"epoch": epoch, "train_loss": loss_sum / n, "val_loss": val_loss,
                        "val_acc": m["accuracy"], "val_f1": m["f1"]})
        print(f"{epoch:02d}/{EPOCHS} train_loss {loss_sum / n:.3f} val_loss {val_loss:.3f} "
              f"val_acc {m['accuracy']:.3f} val_f1 {m['f1']:.3f}")
        sched.step(m["f1"])
        if m["f1"] > best_f1:
            best_f1, bad = m["f1"], 0
            torch.save({"model": MODEL, "state_dict": model.state_dict(), "classes": classes},
                       f"{RUN}_best.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"Ранняя остановка на эпохе {epoch}")
                break
    json.dump(history, open(f"{RUN}_history.json", "w"))

    model.load_state_dict(torch.load(f"{RUN}_best.pt")["state_dict"])
    probs, y = predict(model, test_dl)
    test_m = {k: round(float(v), 4) for k, v in metrics(y, probs).items()}
    print("TEST:", test_m)
    row = {"experiment": EXPERIMENT, "model": MODEL, "epochs": len(history), **test_m}
    pd.DataFrame([row]).to_csv("metrics.csv", mode="a", index=False,
                               header=not os.path.exists("metrics.csv"))


if __name__ == "__main__":
    main()