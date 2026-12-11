"""Public benchmark inputs and predictions must resolve inside the installed package."""
from hashlib import sha256
import unittest

from precipitation_toolkit.cli import ASSETS
from precipitation_toolkit.data.io import read_csv


class PackagedBenchmark(unittest.TestCase):
    def test_source_files_match_custody(self):
        for dataset in ("published/clenahan", "examples/synthetic_csv"):
            directory = ASSETS / dataset
            for source in read_csv(directory)["sources"]:
                with self.subTest(dataset=dataset, file=source["file"]):
                    payload = (directory / source["file"]).read_bytes()
                    self.assertEqual(sha256(payload).hexdigest(), source["sha256"])

    def test_final_sample_beyond_one_day(self):
        from precipitation_toolkit.models.native import Archive

        model = Archive(backend="moments")
        run = "10.4_0.9"
        data = read_csv(ASSETS / "published/clenahan")
        key = next(e["time_hex"] for e in data["events"] if e["run_id"] == run and e["phase"] == "end")
        prediction = model.direct(run)
        self.assertEqual(prediction.status.value, "ok")
        final = next(event for event in prediction.predictions if event.event == "end")
        self.assertGreater(final.time_s, 86400)
        self.assertEqual(final.time_s.hex(), key)
