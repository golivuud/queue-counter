"""Итоговая проверка. Разбиение из 02, загрузка и метрики из 04."""
import argparse
import csv
import json
from configparser import ConfigParser
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from baseline import Tracker, box_iou
from detector import PeopleDetector
from tracking import CONFIG, fill_gaps

SCENES = ("MOT17-10-FRCNN", "MOT17-13-FRCNN", "MOT20-05")


def group_frames(rows, length):
    order = np.argsort(rows[:, 0], kind="stable")
    borders = np.searchsorted(rows[order, 0], np.arange(1, length + 2))
    return [order[left:right] for left, right in zip(borders, borders[1:])]


def load_scene(path):
    info = ConfigParser()
    info.read(path / "seqinfo.ini")
    size = info["Sequence"].getint("seqLength")
    truth = np.loadtxt(path / "gt/gt.txt", delimiter=",", ndmin=2)
    truth = truth[(truth[:, 6] == 1) & (truth[:, 7] == 1), :6]
    detections = np.loadtxt(path / "det/det.txt", delimiter=",", ndmin=2)
    valid = (np.isfinite(detections[:, :7]).all(axis=1) & (detections[:, 6] >= 0)
             & (detections[:, 4:6] > 0).all(axis=1))
    detections = detections[valid, :6]
    return {
        "path": path, "truth": truth,
        "truth_rows": group_frames(truth, size),
        "boxes": [detections[rows, 2:6] for rows in group_frames(detections, size)],
    }


def evaluate(scene, track_ids):
    truth = scene["truth"]
    actual_ids, actual_index = np.unique(truth[:, 1], return_inverse=True)
    actual_counts = np.array([len(rows) for rows in scene["truth_rows"]])
    pred_counts = np.array([len(ids) for ids in track_ids])
    errors = pred_counts - actual_counts
    matching_gt, matching_pred = [], []

    for rows, boxes, ids in zip(scene["truth_rows"], scene["boxes"], track_ids):
        gt_rows, pred_rows = np.where(box_iou(truth[rows, 2:6], boxes) >= 0.5)
        matching_gt.append(rows[gt_rows])
        matching_pred.append(ids[pred_rows])

    gt_rows = np.concatenate(matching_gt)
    pred_ids = np.concatenate(matching_pred)
    max_id = max((int(ids.max()) for ids in track_ids if ids.size), default=0)
    hits = np.zeros((len(actual_ids), max_id + 1), dtype=int)
    np.add.at(hits, (actual_index[gt_rows], pred_ids), 1)
    rows, cols = linear_sum_assignment(hits, maximize=True)
    assignment = np.full(len(actual_ids), -1)
    assignment[rows] = cols
    correct = np.zeros(len(truth), dtype=bool)
    correct[gt_rows[assignment[actual_index[gt_rows]] == pred_ids]] = True
    idtp = int(hits[rows, cols].sum())
    assert idtp == correct.sum()
    return {
        "idf1": 2 * idtp / (actual_counts.sum() + pred_counts.sum()),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt((errors ** 2).mean())),
        "errors": errors, "idtp": idtp, "gt": int(actual_counts.sum()),
        "pred": int(pred_counts.sum()),
    }


def test_scene(scene, video):
    tracker = Tracker(**json.loads(CONFIG.read_text()))
    detector = PeopleDetector() if video else None
    tracks = []
    for frame, boxes in enumerate(scene["boxes"], 1):
        if video:
            path = scene["path"] / "img1" / f"{frame:06d}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            boxes = detector(image)
        tracks.append(dict(tracker.update(frame, boxes)))
    if video:
        fill_gaps(tracks)
    # В режиме MOT сохраняем условия сравнения из 04 без интерполяции.
    inputs = dict(scene, boxes=[list(t.values()) for t in tracks])
    ids = [np.array(list(t), dtype=int) for t in tracks]
    return evaluate(inputs, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true", help="Дополнительно проверить YOLOX на JPG MOT17")
    parser.add_argument("--out", type=Path, default=Path("final_results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for mode in (["public", "yolox"] if args.video else ["public"]):
        results = []
        scenes = SCENES if mode == "public" else SCENES[:2]
        for name in scenes:
            path = Path("data") / name[:5] / "train" / name
            result = test_scene(load_scene(path), mode == "yolox")
            result["scene"] = name
            results.append(result)
            print(name, mode, result["mae"], result["idf1"], flush=True)
        errors = np.concatenate([r["errors"] for r in results])
        totals = {k: sum(r[k] for r in results) for k in ("gt", "pred", "idtp")}
        results.append(dict(scene="total", errors=errors, **totals,
                            mae=np.abs(errors).mean(), rmse=np.sqrt(np.mean(errors**2)),
                            idf1=2 * totals["idtp"] / (totals["gt"] + totals["pred"])))
        with (args.out / (mode + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["scene", "frames", "gt", "pred", "idtp", "mae", "rmse", "idf1_percent"])
            for r in results:
                writer.writerow([r["scene"], len(r["errors"]), r["gt"], r["pred"], r["idtp"],
                                 r["mae"], r["rmse"], 100 * r["idf1"]])


if __name__ == "__main__":
    main()
