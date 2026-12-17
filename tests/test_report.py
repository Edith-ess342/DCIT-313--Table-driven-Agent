"""
Tests for report_builder.py: the numbers in the report must come from the results files.

Creating the PDF itself is not tested here, because it needs an installed browser.

Run from the project root:  python -m unittest discover tests
"""

import re
import unittest
from pathlib import Path

import report_builder as rb


class TestPlaceholders(unittest.TestCase):
    def test_cell_comes_from_the_csv(self):
        expected = next(r for r in rb.read_rows("e1_summary") if r["agent"] == "random")["score"]
        text = rb.render_markdown("{{e1_summary[agent=random].score}}")
        self.assertEqual(text, expected)

    def test_bad_placeholders_stop_the_build(self):
        for bad in ("{{nonsense}}", "{{e1_summary[agent=nobody].score}}", "{{e2_edge_cases[hours=2].score}}"):
            with self.subTest(placeholder=bad), self.assertRaises(ValueError):
                rb.render_markdown(bad)

    def test_formats(self):
        self.assertEqual(rb.format_value("3497040", "size"), "3.5 MB")
        self.assertEqual(rb.format_value("7200", "time"), "2 hours")
        self.assertEqual(rb.format_value("1.790e+108", "sci"), "1.8 × 10<sup>108</sup>")
        self.assertEqual(rb.format_value("32400", "int"), "32,400")

    def test_every_table_can_be_built(self):
        for name, (source, _) in rb.TABLES.items():
            with self.subTest(table=name):
                lines = rb.results_table(name).splitlines()
                self.assertEqual(len(lines), len(rb.read_rows(source)) + 2)  # heading + line


class TestReport(unittest.TestCase):
    def test_report_is_up_to_date(self):
        # Catches new results or an edited template without re-running build-report.
        expected = rb.render_markdown(rb.TEMPLATE.read_text(encoding="utf-8"))
        self.assertEqual(
            rb.REPORT_MD.read_text(encoding="utf-8"), expected, "run: python main.py build-report"
        )

    def test_every_figure_is_in_the_report(self):
        used = set(re.findall(r"\((figures/[^)]+)\)", rb.TEMPLATE.read_text(encoding="utf-8")))
        self.assertEqual(used, {path.as_posix() for path in Path("figures").glob("*.png")})


if __name__ == "__main__":
    unittest.main()
