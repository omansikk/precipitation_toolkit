"""Workbook integration checks."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from precipitation_toolkit.data.quality import readiness
from precipitation_toolkit.data.schema import convert
from openpyxl import load_workbook

from precipitation_toolkit.workbook import translate


class Intake(unittest.TestCase):
    def setUp(self):
        self.share = Path(translate.__code__.co_filename).parent / "_assets/examples"
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.book = load_workbook(BytesIO((self.share / "Intake_synthetic.xlsx").read_bytes()))
        self.addCleanup(self.book.close)
        (self.root / "Synthetic_PSD.csv").write_bytes((self.share / "Synthetic_PSD.csv").read_bytes())

    def intake(self):
        path = self.root / "changed.xlsx"
        self.book.save(path)
        return translate(path, self.root / "custody")

    def test_exact_conversions(self):
        data, notes = self.intake()
        self.assertFalse(notes)
        self.assertEqual(float(data["initial"][0]["Ni_mol"]), .016)
        self.assertEqual(data["initial"][0]["liquid_m3"], "0.0008")
        self.assertEqual(float(data["segments"][0]["Ni_mol_s"]), .000008)
        self.assertEqual(data["segments"][0]["temperature_K"], "333.15")
        self.assertEqual(readiness(data)["runs"][0]["native"], "projectable")
        self.assertEqual(convert("42.000","Ni","mg/L","liquid"), (42/58.6934, "mol/m3"))
        self.assertEqual(convert("1.2","Mn","mol/kg","solvent"), (1.2,"mol/kg"))
        rec = next(m for m in data["measurements"] if m["channel"] == "Co")
        self.assertEqual((rec["value"],rec["loq"],rec["censor"]), ("","0.250","below_loq"))

    def test_duplicate_and_planned_draw(self):
        sheet = self.book["Samples"]
        sheet.append([c.value for c in sheet[2]])
        sheet["J4"] = "planned"
        data, notes = self.intake()
        self.assertTrue(any("Ambiguous run/sample/phase" in n["detail"] for n in notes))
        self.assertTrue(any("Non-actual draw" in n["detail"] for n in notes))
        self.assertEqual(next(e["draw_m3"] for e in data["events"] if e["phase"] == "withdrawal"), "")
        self.assertNotEqual(readiness(data)["runs"][0]["native"], "projectable")

    def test_partial_and_ambiguous_raw_mapping(self):
        self.book["Exports"]["G2"] = '{"columns":{"id":"unknown header"},"constants":{"id":"overlap"}}'
        data, notes = self.intake()
        self.assertTrue(any("Ambiguous mapping" in n["detail"] for n in notes))
        self.assertEqual(data["psd"], [])
        self.assertTrue(any(s["file"] == "Synthetic_PSD.csv" for s in data["sources"]))
        self.assertTrue(list((self.root / "custody").glob("*/Synthetic_PSD.csv")))

    def test_formula_refusal(self):
        self.book["Samples"]["C2"] = "=1/2"
        with self.assertRaisesRegex(ValueError, "formulas"):
            self.intake()


if __name__ == "__main__":
    unittest.main()
