import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

EPOCHS, BS, LR, NC = 30, 32, 1e-3, 19
ROOT, N_TRAIN, N_TOTAL = "data/celeba", 27000, 30000
device = "cuda"

# при горизонтальном флипе левые и правые классы меняются местами
FLIP = torch.arange(NC)
for a, b in ((4, 5), (6, 7), (8, 9)):
    FLIP[a], FLIP[b] = b, a


class Faces(Dataset):
    def __init__(self, train):
        self.ids = range(N_TRAIN) if train else range(N_TRAIN, N_TOTAL)
        self.train = train
        self.jitter = T.ColorJitter(0.2, 0.2, 0.2)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        i = self.ids[k]
        img = Image.open(f"{ROOT}/images/{i}.jpg").convert("RGB")
        mask = torch.from_numpy(np.array(Image.open(f"{ROOT}/masks/{i}.png"))).long()
        if self.train:
            img = self.jitter(img)
            if torch.rand(1) < 0.5:
                img, mask = TF.hflip(img), FLIP[mask.flip(-1)]
        img = TF.normalize(TF.to_tensor(img), [0.5] * 3, [0.5] * 3)
        return img, mask


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
    )


class UNet(nn.Module):
    def __init__(self, nc=NC, ch=(32, 64, 128, 256)):
        super().__init__()
        self.enc = nn.ModuleList([block(i, o) for i, o in zip((3,) + ch[:-1], ch)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(3, 0, -1)])
        self.dec = nn.ModuleList([block(ch[i], ch[i - 1]) for i in range(3, 0, -1)])
        self.head = nn.Conv2d(ch[0], nc, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for up, dec, s in zip(self.up, self.dec, skips[-2::-1]):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


@torch.no_grad()
def miou(model, loader):
    model.eval()
    cm = torch.zeros(NC, NC, device=device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda"):
            p = model(x).argmax(1)
        cm += torch.bincount(y.flatten() * NC + p.flatten(), minlength=NC * NC).view(NC, NC)
    iou = cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag())
    return iou.nanmean().item()


def main():
    train_dl = DataLoader(Faces(True), BS, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    val_dl = DataLoader(Faces(False), BS, num_workers=4, pin_memory=True)

    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(train_dl))
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    best = 0
    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        score = miou(model, val_dl)
        if score > best:
            best = score
            torch.save(model.state_dict(), "unet_celeba.pt")
        print(f"epoch {epoch + 1}/{EPOCHS} | mIoU {score:.4f}")


if __name__ == "__main__":
    main()