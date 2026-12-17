"""Проверка работающего сервера. Перед запуском выполните python app.py."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

URL = "http://127.0.0.1:8050/"
CHECKOUT = dict(waiting=[690, 75, 850, 320], service=[690, 320, 850, 425])
OTHER = {
    "reception": ("3932f6aed88ddeafb21e1e2f09c3e240b13d91836f86adf3d6ee73f42c90b933",
                  dict(waiting=[370, 398, 735, 432], service=[210, 360, 370, 432])),
    "security": ("496ee0e139ce42706e51be3bd1c271a0c3bbc6e3dd34905985fd11c3855f9904",
                 dict(waiting=[540, 350, 960, 540], service=[320, 350, 540, 540])),
}


def post(action, data, settings=None, status=200):
    query = urlencode({"settings": json.dumps(settings or {})})
    request = Request(URL + action + "?" + query, data,
                      {"Content-Type": "application/octet-stream"})
    try:
        response = urlopen(request, timeout=300)
    except HTTPError as exc:
        response = exc
    with response:
        payload = json.load(response)
        if response.status != status:
            raise RuntimeError(response.status, payload.get("error"))
        return payload


def measure(data, zones, runs):
    meta = post("preview", data)
    seconds = []
    for _ in range(runs):
        start = perf_counter()
        result = post("analyze", data, dict(**zones, model="yolox", recompute=True))
        seconds.append(perf_counter() - start)
        assert meta["count"] == len(result["rows"])
    rows = result["rows"]
    summary = dict(frames=len(rows), fps=meta["fps"], width=meta["width"], height=meta["height"],
                   seconds=seconds, processing_fps=len(rows)/median(seconds),
                   max_queue=max(r["queue_length"] for r in rows), events=result["events"])
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in OTHER:
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--out", type=Path, default=Path("final_results/app.json"))
    args = parser.parse_args()
    with urlopen(URL, timeout=10) as response:
        assert "Анализ очереди" in response.read().decode()
    data = Path("static/checkout.mp4").read_bytes()
    checks = {}
    for key, body, settings in [
        ("empty", b"", {}), ("invalid", b"broken", {}),
        ("bad_area", data, dict(**CHECKOUT, area=-1)),
        ("bad_zone", data, CHECKOUT | {"service": [0, 0, 1300, 500]}),
        ("bad_model", data, dict(**CHECKOUT, model="unknown")),
    ]:
        checks[key] = post("analyze", body, settings, status=400)["error"]
    report = {"http_400": checks}
    report["checkout"], rows = measure(data, CHECKOUT, 3)
    assert rows[0]["queue_length"] == 1 and rows[-1]["queue_length"] == 0
    assert len(report["checkout"]["events"]) == 1
    for name, (digest, zones) in OTHER.items():
        path = getattr(args, name)
        if not path:
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Другая запись: {path}")
        summary, rows = measure(data, zones, 1)
        if name == "reception":
            # Ручная оценка по положению посетительницы в зелёной футболке.
            truth = np.array([int(83 <= r["frame"] < 581) for r in rows])
            errors = np.array([r["queue_length"] for r in rows]) - truth
            summary.update(mae=float(np.abs(errors).mean()),
                           rmse=float(np.sqrt((errors**2).mean())),
                           reference_seconds=(581-83)/summary["fps"])
        report[name] = summary
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
