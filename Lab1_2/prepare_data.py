import os
import pandas as pd
from PIL import Image
from multiprocessing import Pool
from sklearn.model_selection import train_test_split

RAW = r"D:\datasets\fashion\raw\fashion-dataset"
OUT = r"D:\datasets\fashion\data"
SIZE = (96, 128)
os.makedirs(os.path.join(OUT, "images"), exist_ok=True)

def resize(args):
    src, dst = args
    if os.path.exists(dst):
        return True
    try:
        Image.open(src).convert("RGB").resize(SIZE, Image.BICUBIC).save(dst, quality=92)
        return True
    except Exception:
        return False

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(RAW, "styles.csv"), on_bad_lines="skip")
    df["rel"] = "images/" + df["id"].astype(str) + ".jpg"      # относительный путь для splits.csv
    df["src"] = df["rel"].map(lambda p: os.path.join(RAW, p))
    df["dst"] = df["rel"].map(lambda p: os.path.join(OUT, p))
    df = df[df["src"].map(os.path.exists)]
    df = df.dropna(subset=["articleType", "productDisplayName"])

    with Pool(6) as p:
        ok = p.map(resize, zip(df["src"], df["dst"]), chunksize=64)
    df = df[ok].drop(columns=["src", "dst"])

    vc = df["articleType"].value_counts()
    print(vc.head(50).to_string())
    print("classes:", len(vc), " images:", len(df))

    df = df[df["articleType"].isin(vc[vc >= 500].index)]
    train, rest = train_test_split(df, test_size=0.30, stratify=df["articleType"], random_state=42)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["articleType"], random_state=42)
    pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]) \
      .to_csv(os.path.join(OUT, "splits.csv"), index=False)
    print("Accepted:", len(df), "images,", df["articleType"].nunique(), "classes")