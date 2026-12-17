"""Подсчёт людей на тестовой части ShanghaiTech по правилам 02.ipynb."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from detector import PeopleDetector


def test_images(root):
    seen = set()
    for part in ("A", "B"):
        (folder,) = root.rglob(f"part_{part}")
        for split in ("train", "test"):
            directory = folder / f"{split}_data"
            labels = next(p for p in directory.iterdir()
                          if p.name in {"ground_truth", "ground-truth"})
            for path in sorted((directory / "images").glob("*.jpg")):
                label = labels / f"GT_{path.stem}.mat"
                if not label.is_file():
                    raise FileNotFoundError(label)
                digest = sha256(path.read_bytes()).hexdigest()
                if digest in seen:
                    print("Повтор исключён:", path)
                    continue
                seen.add(digest)
                if split == "test":
                    points = loadmat(label)["image_info"][0, 0][0, 0][0]
                    yield part, path, int(np.isfinite(points).all(axis=1).sum())


def evaluate(root):
    detector = PeopleDetector()
    rows = []
    for part, path, actual in test_images(root):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Не удалось прочитать {path}")
        predicted = len(detector(image))
        rows.append((part, path.name, actual, predicted, predicted - actual))
    return rows


def metrics(rows):
    for part in ("A", "B", "total"):
        subset = [row[2:] for row in rows if part == "total" or row[0] == part]
        if not subset:
            raise ValueError(f"Нет тестовых данных для {part}")
        actual, predicted, errors = np.array(subset, dtype=np.int64).T
        yield (part, len(subset), actual.sum(), predicted.sum(), np.abs(errors).mean(),
               np.sqrt(np.mean(errors**2)), int((errors < 0).sum()))


def plot_counts(rows, path):
    import matplotlib.pyplot as plt

    actual, predicted = np.array([r[2:4] for r in rows]).T
    groups = np.digitize(actual, [50, 100, 200, 500], right=True)
    names = ["До 50", "51–100", "101–200", "201–500", "Более 500"]
    means = [predicted[groups == i].mean() for i in range(len(names))]
    labels = [f"{name}\n(n = {(groups == i).sum()})" for i, name in enumerate(names)]
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    bars = ax.bar(labels, means, width=0.58, color="#286380")
    ax.bar_label(bars, labels=[f"{v:.1f}".replace(".", ",") for v in means], padding=3)
    ax.set_ylim(0, 20)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_ylabel("Средний прогноз, чел.")
    ax.set_xlabel("Число людей по разметке, n — число изображений", labelpad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ShanghaiTech"))
    parser.add_argument("--out", type=Path, default=Path("final_results"))
    args = parser.parse_args()
    rows = evaluate(args.data)
    summary = list(metrics(rows))
    if [r[1] for r in summary] != [181, 316, 497]:
        raise ValueError("Разбиение не совпадает с заданием 02. Проверьте набор данных.")
    args.out.mkdir(exist_ok=True, parents=True)
    plot_counts(rows, args.out / "shanghai_counts.png")
    for name, header, values in [
        ("shanghai_images", "part,image,actual,predicted,error", rows),
        ("shanghai", "part,images,actual,predicted,mae,rmse,undercount_images", summary),
    ]:
        with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(values)


if __name__ == "__main__":
    main()
