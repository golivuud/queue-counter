"""Подготовка траекторий и расчёт показателей по зонам."""
import hashlib
import json
from pathlib import Path

from baseline import Queue, Tracker, track_video
from detector import PeopleDetector

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "experiment_results/tracker.json"
EXAMPLES = ("checkout", "airport")


def detect(path, model, info=None, samples=None):
    tracker = Tracker(**json.loads(CONFIG.read_text()))
    detector = PeopleDetector() if model == "yolox" else None
    frames = []
    for image, tracks, fps in track_video(str(path), tracker, detector):
        if len(frames) >= 3000 or (info and image.shape[:2] != (info["height"], info["width"])):
            raise ValueError("Превышен лимит кадров или изменилось разрешение.")
        if samples is not None:
            samples(len(frames), image)
        frames.append({k: list(map(int, box)) for k, box in tracks})
    if info and len(frames) < info["count"]:
        raise ValueError("Видео обрывается до последнего кадра.")
    return frames


def fill_gaps(frames):
    """Интерполяция только между наблюдениями одного ID, без экстраполяции."""
    last = {}
    filled = [set() for _ in frames]
    for i, current in enumerate(frames):
        for key, box in current.items():
            if key in last:
                j = last[key]
                before = frames[j][key]
                for t in range(j + 1, i):
                    frames[t][key] = [round(a + (b-a) * (t-j) / (i-j))
                                      for a, b in zip(before, box)]
                    filled[t].add(key)
            last[key] = i
    return filled


def summarize(frames, fps, waiting, service, area):
    filled = fill_gaps(frames)
    queue = Queue(waiting, service, fps, area)
    rows, events = [], []
    for i, current in enumerate(frames):
        previous = queue.entered.copy()
        row = queue.update(i + 1, current.items(), current)
        boxes = []
        for key, (x, y, w, h) in current.items():
            x1, y1, x2, y2 = service
            serving = x1 <= x + w / 2 < x2 and y1 <= y + h < y2
            zone = 2 if serving else int(key in queue.entered)
            boxes.append([key, x, y, w, h, zone, key in filled[i]])
            if serving and key in previous:
                start = previous[key] - 1
                events.append(dict(id=key, start=start, end=i, seconds=(i-start)/fps,
                                   first_seen=start == 0 or key not in frames[start-1],
                                   estimated=key in filled[i] or key in filled[start]))
        row["completed_wait_s"] = []
        rows.append(dict(frame=i+1, boxes=boxes, **row))

    # Краткое пересечение границы не подтверждает смену зоны.
    minimum = max(2, round(0.4 * fps))
    confirmed = []
    for event in events:
        start, end = event["start"], event["end"]
        if end - start < minimum or end + minimum > len(rows):
            continue
        if all(any(box[0] == event["id"] and box[5] == 2 for box in row["boxes"])
               for row in rows[end:end+minimum]):
            confirmed.append(event)
            rows[end]["completed_wait_s"].append(event["seconds"])
    return dict(rows=rows, events=confirmed)


def signature(path):
    digest = hashlib.sha256()
    for item in (path, CONFIG, ROOT/"detector.py", ROOT/"baseline.py", ROOT/"models/tiny.onnx"):
        digest.update(item.read_bytes())
    return digest.hexdigest()


def example_tracks(name):
    video = ROOT / "static" / (name + ".mp4")
    cache = ROOT / "models" / (name + ".json")
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved["signature"] == signature(video):
            return [{int(k): v for k, v in frame.items()} for frame in saved["frames"]]
    return detect(video, "yolox")


if __name__ == "__main__":
    for name in EXAMPLES:
        video = ROOT / "static" / (name + ".mp4")
        frames = detect(video, "yolox")
        cache = ROOT / "models" / (name + ".json")
        cache.write_text(json.dumps(dict(signature=signature(video), frames=frames)))
        print(name, len(frames))
