import unittest

from app import ROOT, process
from tracking import summarize
from baseline import Queue, Tracker


class AppTests(unittest.TestCase):
    def test_transition(self):
        queue = Queue((0, 0, 50, 100), (50, 0, 100, 100), 10, 4)
        tracker = Tracker(0.3, 8)
        for frame, x in enumerate([30, 35, 40, 45], 1):
            tracks = tracker.update(frame, [(x, 0, 20, 80)])
            row = queue.update(frame, tracks, tracker.active)
            self.assertEqual(row["queue_length"], int(frame < 3))
            self.assertEqual(row["density_m2"], 0.25 if frame < 3 else 0)
            self.assertEqual(row["completed_wait_s"], [0.2] if frame == 3 else [])

    def test_bad_file(self):
        for data in (b"", b"invalid"):
            with self.assertRaises(ValueError):
                process(data, "preview", {})

    def test_video(self):
        data = (ROOT / "static/checkout.mp4").read_bytes()
        settings = dict(waiting=[690, 75, 850, 320], service=[690, 320, 850, 425],
                        model="yolox", example="checkout", area=4)
        rows = process(data, "analyze", settings)["rows"]
        self.assertEqual(len(rows), 166)
        self.assertEqual(rows[0]["density_m2"], 0.25)
        self.assertEqual(rows[-1]["density_m2"], 0)
        for bad in (dict(area=-1), dict(waiting=[0, 0, 1300, 360])):
            with self.assertRaises(ValueError):
                process(data, "analyze", settings | bad)

    def test_short_boundary_crossing(self):
        tracks = [{1: [x, 0, 10, 30]} for x in [20]*8 + [55] + [20]*4]
        result = summarize(tracks, 10, [0, 0, 50, 50], [50, 0, 90, 50], None)
        self.assertEqual(result["events"], [])
        self.assertFalse(any(row["completed_wait_s"] for row in result["rows"]))

    def test_gap_and_partial_wait(self):
        tracks = [{1: [20, 0, 10, 30]}, {}, {1: [30, 0, 10, 30]}, {1: [35, 0, 10, 30]}]
        tracks.extend({1: [55, 0, 10, 30]} for _ in range(5))
        result = summarize(tracks, 10, [0, 0, 50, 50], [50, 0, 90, 50], None)
        self.assertTrue(result["rows"][1]["boxes"][0][-1])
        self.assertEqual(result["events"][0]["seconds"], 0.4)
        self.assertTrue(result["events"][0]["first_seen"])

    def test_checkout(self):
        data = (ROOT / "static/checkout.mp4").read_bytes()
        settings = dict(waiting=[690, 75, 850, 320], service=[690, 320, 850, 425],
                        model="yolox", example="checkout")
        demo = process(data, "analyze", settings)
        fresh = process(data, "analyze", settings | {"recompute": True})
        for result in (demo, fresh):
            self.assertEqual(len(result["rows"]), 166)
            self.assertEqual(len(result["events"]), 1)
            event = result["events"][0]
            self.assertEqual(event["start"], 0)
            self.assertTrue(4 < event["seconds"] < 6)
            self.assertEqual(result["rows"][event["end"]]["queue_length"], 0)
            self.assertTrue(event["first_seen"])
