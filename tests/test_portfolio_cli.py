import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from quantengine.__main__ import main
from w24_quant_engine import __version__, render_report

SAMPLE = """time,open,high,low,close,target
2025-01-01T00:00:00Z,100,100,100,100,1
2025-01-02T00:00:00Z,100,100,100,100,0
2025-01-03T00:00:00Z,120,120,120,120,0
"""


class PortfolioCLITests(unittest.TestCase):
    def invoke(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["portfolio", *args])
        return output.getvalue()

    def bad(self, *args):
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as exit_code:
            self.invoke(*args)
        self.assertEqual(exit_code.exception.code, 2)
        self.assertIn("error:", errors.getvalue())
        self.assertNotIn("Traceback", errors.getvalue())
        return errors.getvalue()

    def test_default_demo_is_reproducible(self):
        out = self.invoke("--demo", "--json")
        self.assertEqual(out, self.invoke("--demo", "--json"))
        data = json.loads(out)
        self.assertEqual(data["version"], __version__)
        self.assertEqual(len(data["time"]), 180)
        self.assertTrue(data["synthetic"])
        self.assertEqual(len(data["validation"]["folds"]), 6)
        self.assertEqual(len(data["assets"]), 3)
        self.assertEqual(data["config"]["initial_cash"], "10000")
        self.assertEqual(data["summary"]["final_equity"], data["equity"][-1])
        for f in data["fills"]:
            self.assertEqual(f["execution_index"], f["decision_index"] + 1)
            self.assertIsInstance(f["price"], str)

    def test_fixed_window_prints_no_validation(self):
        data = json.loads(self.invoke("--demo", "--window", "9", "--json"))
        self.assertEqual(data["window"], 9)
        self.assertIsNone(data["validation"])
        self.assertEqual(len(data["time"]), 272)

    def test_zero_fills(self):
        data = json.loads(self.invoke("--demo", "--window", "300", "--json"))
        self.assertEqual(data["fills"], [])
        self.assertEqual(float(data["summary"]["fees"]), 0)
        self.assertEqual(float(data["summary"]["total_return"]), 0)

    def test_target_files_reserve_and_no_source_path_disclosure(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp, "one.csv"), Path(tmp, "two.csv")
            a.write_text(SAMPLE, encoding="utf-8-sig")
            b.write_text(SAMPLE.replace(",1\n", ",0\n"), encoding="utf-8")
            output = self.invoke("--asset", f"ONE={a}", "--asset", f"TWO={b}",
                                 "--targets", "--weight", "ONE=.4", "--weight", "TWO=.45",
                                 "--cash", "1000", "--fee-bps", "0", "--slippage-bps", "0", "--json")
            self.assertNotIn(tmp, output)
            d = json.loads(output)
            self.assertFalse(d["synthetic"])
            self.assertEqual(float(d["summary"]["final_equity"]), 1080)
            self.assertEqual(float(d["reserve"]), 150)
            self.assertEqual([f["symbol"] for f in d["fills"]], ["ONE", "ONE"])

    def test_second_asset_validation_errors_name_the_symbol_without_file_data(self):
        with TemporaryDirectory() as tmp:
            good, bad = Path(tmp, "first.csv"), Path(tmp, "private.csv")
            good.write_text(SAMPLE, encoding="utf-8")
            for broken, reason in (
                (SAMPLE.replace(",target", ""), "missing columns: target"),
                (SAMPLE.replace(",1\n", ",private-value\n"), "CSV line 2: target must be 0 or 1"),
                (SAMPLE.replace("2025-01-02T00:00:00Z", "private-value"), "CSV line 3: invalid timestamp"),
            ):
                with self.subTest(reason=reason):
                    bad.write_text(broken, encoding="utf-8")
                    error = self.bad("--asset", f"GOOD={good}", "--asset", f"BAD={bad}", "--targets")
                    self.assertIn(f"BAD: {reason}", error)
                    self.assertNotIn(str(bad), error)
                    self.assertNotIn("private-value", error)

    def test_one_asset_keeps_the_unprefixed_error(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "single.csv")
            path.write_text(SAMPLE.replace(",target", ""), encoding="utf-8")
            error = self.bad("--asset", f"ONLY={path}", "--targets")
            self.assertIn("error: missing columns: target", error)

    def test_complete_embedded_ledger_matches_cli(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "sample.html")
            d = json.loads(self.invoke("--demo", "--report", str(path), "--json"))
            html = path.read_text(encoding="utf-8")
            payload = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
            self.assertEqual(json.loads(payload), d)
            self.assertNotIn("<script src", html)
            self.assertNotIn("<!--LEDGER-->", html)
            self.assertIn("default-src 'none'", html)

    def test_data_stays_inert_in_html(self):
        marker = "</script><b>unexpected</b> & \u2028"
        html = render_report({"synthetic": marker})
        self.assertNotIn(marker, html)
        self.assertNotIn("<b>unexpected</b>", html)
        self.assertIn(r"\u003c/script\u003e", html)

    def test_report_never_overwrites_an_existing_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "existing.html")
            path.write_text("keep", encoding="utf-8")
            self.bad("--demo", "--report", str(path))
            self.assertEqual(path.read_text(encoding="utf-8"), "keep")
            self.bad("--demo", "--report", str(path.with_suffix(".csv")))

    def test_reject_conflicting_parameters_and_duplicate_symbols(self):
        for options in ([], ["--demo", "--targets"], ["--demo", "--asset", "A=x"],
                        ["--asset", "A=one", "--asset", "A=two"], ["--asset", "A"],
                        ["--demo", "--window", "2", "--gap", "0"], ["--demo", "--train", "0"],
                        ["--demo", "--weight", "A=1", "--weight", "A=2"],
                        ["--demo", "--windows", "2", "2"], ["--demo", "--delay", "0"]):
            with self.subTest(options=options):
                self.bad(*options)

    def test_summary_labels_test_period(self):
        text = self.invoke("--demo", "--train", "90", "--windows", "4", "6",
                           "--gap", "1", "--test", "30")
        self.assertIn("6 folds, 180 bars, unused trailing bars: 1", text)
        self.assertIn("Synthetic demo", text)
