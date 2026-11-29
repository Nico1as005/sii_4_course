import os
from functools import partial
from multiprocessing import Pool

import numpy as np
from PIL import Image

ROOT = "CelebAMask-HQ"  # папка, куда распакован архив
DST, S = "data/celeba", 256
LABELS = ["skin", "nose", "eye_g", "l_eye", "r_eye", "l_brow", "r_brow", "l_ear", "r_ear",
          "mouth", "u_lip", "l_lip", "hair", "hat", "ear_r", "neck_l", "neck", "cloth"]


def find(root, name):
    for d, dirs, _ in os.walk(root):
        if name in dirs:
            return os.path.join(d, name)
    raise FileNotFoundError(f"{name} не найдена в {root}")


def process(i, img_dir, mask_dir):
    img = Image.open(f"{img_dir}/{i}.jpg").convert("RGB").resize((S, S), Image.BILINEAR)
    mask = np.zeros((512, 512), np.uint8)
    for k, name in enumerate(LABELS, 1):
        p = f"{mask_dir}/{i // 2000}/{i:05d}_{name}.png"
        if os.path.exists(p):
            mask[np.array(Image.open(p).convert("L")) > 0] = k
    Image.fromarray(mask).resize((S, S), Image.NEAREST).save(f"{DST}/masks/{i}.png")
    img.save(f"{DST}/images/{i}.jpg", quality=95)


if __name__ == "__main__":
    img_dir = find(ROOT, "CelebA-HQ-img")
    mask_dir = find(ROOT, "CelebAMask-HQ-mask-anno")
    os.makedirs(f"{DST}/images", exist_ok=True)
    os.makedirs(f"{DST}/masks", exist_ok=True)
    with Pool() as pool:
        pool.map(partial(process, img_dir=img_dir, mask_dir=mask_dir), range(30000), chunksize=100)