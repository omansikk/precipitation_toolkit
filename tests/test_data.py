import copy
from math import log, nextafter
from pathlib import Path
import tempfile
import unittest

from precipitation_toolkit.data.adapters import mapped_import
from precipitation_toolkit.data.external import evaluate, Reading
from precipitation_toolkit.data.io import csv_rows, preserve, read_csv, read_xlsx, write_csv
from precipitation_toolkit.data.native import atom_cdf, project_atoms
from precipitation_toolkit.data.quality import psd_mass, quantile_bin_check, readiness, recovered_inventory_check, validate
from precipitation_toolkit.data.schedule import project, ScheduleError
from precipitation_toolkit.data.schema import clock, convert, event_key, row

from precipitation_toolkit.cli import ASSETS

BASE = ASSETS / "examples"


class Intake(unittest.TestCase):
    def setUp(self):
        self.data = read_csv(BASE / "synthetic_csv")

    def codes(self):
        return {i.category for i in validate(self.data)}

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            write_csv(self.data, t)
            self.assertEqual(self.data, read_csv(t))

        self.assertEqual(self.data, read_xlsx(BASE / "Synthetic_fed_batch.xlsx"))
        self.assertTrue(all(not v for v in read_xlsx(BASE / "Canonical_template.xlsx").values()))

    def test_units_zero_loq_and_repeats(self):
        ms = {m["id"]: m for m in self.data["measurements"]}
        self.assertEqual(ms["N-F"]["value"], "0")
        self.assertEqual(ms["ICP-Co"]["value"], "")
        self.assertEqual(ms["ICP-Co"]["censor"], "below_loq")
        self.assertEqual(ms["ICP-Mn"]["censor"], "missing")
        self.assertFalse(readiness(self.data)["runs"][0]["iid_measurement_candidate"])
        self.assertEqual(convert("2","Ni","mol/kg","solvent",liquid_m3=.005,solvent_kg=4),
                         (1600., "mol/m3"))
        self.assertAlmostEqual(convert("58.6934","Ni","mg/L","liquid")[0], 1.)
        with self.assertRaises(ValueError):
            convert("1","Ni","mol/L","solvent")

        ms["ICP-Ni"]["unit"] = ""
        self.assertIn("unit_or_value", self.codes())
        ms["ICP-Co"]["value"] = "0"
        self.assertIn("invalid_schema", self.codes())

    def test_duplicates_and_missing_source(self):
        self.data["runs"].append(copy.copy(self.data["runs"][0]))
        self.data["events"][0]["source_id"] = "nonexistent"
        issues = validate(self.data)
        self.assertIn("Duplicate stable ID", {i.message for i in issues})
        self.assertIn("Unknown source", {i.message for i in issues})

    def test_invalid_bins_and_distribution_types(self):
        bins = self.data["psd"]
        psd = self.data["measurements"][0]
        self.assertEqual(psd_mass(psd,bins), [.25,.75])
        for method, v1, v2 in (("density_d", .125, .125),
                               ("density_ln_d", .25/log(6/4), .75/log(12/6)),
                               ("cdf", .25, 1.)):
            b = [bins[0] | {"value": str(v1)}, bins[1] | {"value": str(v2)}]
            weights = psd_mass(psd | {"method": method, "basis": "number"}, b)
            self.assertAlmostEqual(sum(weights),1.)

        bins[0]["right"] = "7"
        self.assertIn("invalid_psd", self.codes())
        bins[0]["right"], bins[1]["value"] = "6","74"
        self.assertIn("invalid_psd", self.codes())
        psd["basis"] = ""
        self.assertIn("invalid_psd", self.codes())

    def test_psd_oracle(self):
        self.assertEqual(project_atoms([1, 2, 3], [.2, .4, .4], [1,2,3]), [.2,.8])
        self.assertEqual(atom_cdf([1, 2, 3], [.25,.5,.25], [.9,1,1.8,2,3,4]),
                         [0,.25,.25,.75,1,1])
        with self.assertRaises(ValueError):
            project_atoms([1,2], [.4,.4], [1,2,3])

    def test_only_compatible_scalar_and_psd(self):
        psd = self.data["measurements"][0]
        dv = next(m for m in self.data["measurements"] if m["channel"] == "DV50")
        self.assertEqual(quantile_bin_check(psd,self.data["psd"],dv), "comparison_unavailable")
        dv |= {"instrument": psd["instrument"], "method": "same_curve_inverse_cdf"}
        self.assertEqual(quantile_bin_check(psd,self.data["psd"],dv), "consistent_with_bin_support")
        self.assertEqual(quantile_bin_check(psd,self.data["psd"],dv | {"value":"5"}), "outside_quantile_bin_support")

    def test_independent_interval_ledger(self):
        args = dict(delivered_uncertainty_mol=.1,recovered_uncertainty_mol=.1,
                    initial_included=True, representative=True, same_element_and_boundary=True, source="Fixture")
        self.assertEqual(recovered_inventory_check(1,1.4,**args)["status"], "recovery_exceeds_inventory")
        self.assertEqual(recovered_inventory_check(1,1.1,**args)["status"], "conditionally_consistent")
        self.assertEqual(recovered_inventory_check(1,None,**args)["status"], "missing_measurement")

    def test_schedule_and_unsupported_capabilities(self):
        schedule = project(self.data,"SYN-01")
        self.assertEqual([k[3] for k in schedule.keys], ["pre_sample","pre_sample","post_sample","end"])
        self.assertEqual(schedule.keys[1][2],schedule.keys[2][2])
        for table, field, value, category in (
            ("events","time_hex","","missing_forcing"),
            ("events","time_uncertainty_s","0.1","unsupported_capability"),
            ("segments","temperature_K","350","unsupported_capability"),
            ("segments","overflow_m3_s","1e-8","unsupported_capability"),
            ("runs","seed_mass_kg","0.001","unsupported_capability"),
            ("initial","solvent_kg","","missing_forcing"),
            ("initial","suspension_m3","0.001","unsupported_capability"),
        ):
            d = copy.deepcopy(self.data)
            d[table][0][field] = value
            with self.assertRaises(ScheduleError) as err:
                project(d,"SYN-01")

            self.assertEqual(err.exception.category,category)

    def test_exact_external_and_partial(self):
        e, e2 = self.data["events"][:2]
        key, key2 = event_key(e),event_key(e2)
        shifted = nextafter(clock(key[2]),float("inf")).hex()
        requests = [(key,"x"),(key2,"x")]
        caps = {"x": ("1","explicit")}
        def external(exp, reqs):
            self.assertEqual(exp["run"]["id"],"SYN-01")
            yield Reading(key,"x",0.,"1","explicit")

        result = evaluate(external,self.data,"SYN-01",requests,caps,provenance="test")
        self.assertEqual(result["status"],"partial")
        self.assertEqual(result["values"][0].value,0.)
        self.assertEqual(result["missing"],requests[1:])
        self.assertEqual(evaluate(external,self.data,"SYN-01",
            [((key[0],key[1],shifted,key[3]),"x")],caps,provenance="test")["status"],"unsupported_capability")

    def test_bad_csv_and_raw_mapping(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            p = root/"bad.csv"
            p.write_text("a,a\n1,2\n")
            with self.assertRaises(ValueError):
                csv_rows(p)

            p.write_text("a,b\n1\n")
            with self.assertRaises(ValueError):
                csv_rows(p)

            p.write_text("ID;Assay\nreading;0,125\n")
            fixed = dict(channel="ammonia_N",unit="mol/L",basis="liquid",event_id="s2:pre_sample",
                         censor="observed", repeat_type="none", method="operational_total")
            src, measurements, _ = mapped_import(p,kind="ammonia",columns={"id":"ID","value":"Assay"},
                                                 constants=fixed,custody=root/"raw",delimiter=";",decimal=",")
            self.assertEqual(measurements[0]["value"],"0.125")
            self.assertIn("0,125",measurements[0]["raw"])
            self.assertEqual(preserve(p,root/"raw"),src["sha256"])
            p.write_text("ID;Assay\nreading;0,125\nreading;0,2\n")
            with self.assertRaisesRegex(ValueError,"duplicate"):
                mapped_import(p,kind="ammonia",columns={"id":"ID","value":"Assay"},constants=fixed,
                              custody=root/"raw",delimiter=";",decimal=",")

    def test_bad_workbook_formula(self):
        from openpyxl import load_workbook
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/"bad.xlsx"
            workbook = load_workbook(BASE / "Canonical_template.xlsx")
            workbook["runs"]["A2"] = "=1+1"
            workbook.save(p)
            with self.assertRaisesRegex(ValueError,"formulas"):
                read_xlsx(p)


if __name__ == "__main__":
    unittest.main()
