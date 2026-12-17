"""Локальный веб-клиент для оценки очереди."""
import asyncio
import base64
import json
import math
import tempfile
from pathlib import Path

import cv2
import tornado.web

from tracking import EXAMPLES, detect, example_tracks, summarize

ROOT = Path(__file__).resolve().parent
LIMIT = 100 * 1024**2


def jpeg(image):
    return base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()


def inspect_video(path):
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Видео не открывается. Проверьте файл и кодек.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or not 1 <= count <= 3000:
            raise ValueError("Проверьте частоту кадров и длину видео (1–3000 кадров).")
        ok, image = cap.read()
        if not ok:
            raise ValueError("Не удалось прочитать первый кадр.")
        h, w = image.shape[:2]
        if w < 64 or h < 128 or w * h > 2073600:
            raise ValueError("Нужен кадр от 64 × 128 до 2 073 600 пикселей.")
        return dict(width=w, height=h, fps=fps, count=int(count), image=jpeg(image))
    finally:
        cap.release()


def process(data, action, settings):
    if not data or len(data) > LIMIT:
        raise ValueError("Выберите непустое видео до 100 МБ.")
    if data[4:8] != b"ftyp" and data[8:12] != b"AVI ":
        raise ValueError("Поддерживаются MP4, MOV и AVI.")
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "video")
        Path(path).write_bytes(data)
        info = inspect_video(path)
        if action == "preview":
            return info
        w, h = info["width"], info["height"]
        if not isinstance(settings, dict):
            raise ValueError("Проверьте параметры.")
        for zone in ("waiting", "service"):
            rect = settings.get(zone)
            if (not isinstance(rect, list) or len(rect) != 4
                    or any(type(v) is not int for v in rect)
                    or not 0 <= rect[0] < rect[2] <= w
                    or not 0 <= rect[1] < rect[3] <= h):
                raise ValueError("Выделите обе зоны внутри кадра.")
        area = settings.get("area")
        if area is not None and (type(area) not in (int, float)
                                 or not 0.01 <= area <= 1000000):
            raise ValueError("Площадь должна быть от 0,01 до 1 000 000 м².")
        model = settings.get("model", "hog")
        if model not in ("hog", "yolox"):
            raise ValueError("Выберите доступный детектор.")
        samples = []
        step = math.ceil(info["count"] / 48)

        def sample(i, image):
            if i % step == 0:
                samples.append(dict(index=i, image=jpeg(image)))

        cached = settings.get("example")
        if (cached in EXAMPLES and model == "yolox" and not settings.get("recompute")
                and not settings.get("fallback")
                and data == (ROOT / "static" / (cached + ".mp4")).read_bytes()):
            frames = example_tracks(cached)
        else:
            frames = detect(path, model, info, sample if settings.get("fallback") else None)
        result = summarize(frames, info["fps"], settings["waiting"], settings["service"], area)
        return dict(**result, samples=samples)


class Video(tornado.web.RequestHandler):
    async def post(self, action):
        if self.request.headers.get("Content-Type") != "application/octet-stream":
            raise tornado.web.HTTPError(415)
        try:
            settings = json.loads(self.get_query_argument("settings", "{}"))
            self.write(await asyncio.to_thread(process, self.request.body, action, settings))
        except ValueError as exc:
            self.set_status(400)
            self.write(dict(error=str(exc)))
        except (OSError, cv2.error, TypeError):
            self.set_status(500)
            self.write(dict(error="Проверьте видео и файл настроек трекера."))


class Home(tornado.web.RequestHandler):
    def get(self):
        self.render(str(ROOT / "index.html"))


async def main():
    app = tornado.web.Application([
        (r"/", Home), (r"/(preview|analyze)", Video)
    ], static_path=str(ROOT / "static"))
    app.listen(8050, address="127.0.0.1", max_body_size=LIMIT)
    print("http://127.0.0.1:8050", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
