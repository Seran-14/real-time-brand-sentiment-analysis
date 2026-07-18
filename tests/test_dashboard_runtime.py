import logging
import os
import runpy
import tempfile
import unittest
import warnings
from io import BytesIO
from pathlib import Path
from unittest.mock import patch


PROJECT_DIR = Path(__file__).resolve().parents[1]


class DashboardRuntimeTest(unittest.TestCase):
    def test_dashboard_resolves_assets_outside_project_directory(self):
        previous_directory = Path.cwd()
        previous_log_level = logging.root.manager.disable

        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                os.chdir(temporary_directory)
                logging.disable(logging.CRITICAL)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with patch("time.sleep"):
                        namespace = runpy.run_path(str(PROJECT_DIR / "dashboard.py"))
        finally:
            logging.disable(previous_log_level)
            os.chdir(previous_directory)

        self.assertEqual(namespace["PROJECT_DIR"], PROJECT_DIR)
        self.assertEqual(
            namespace["SAMPLE_DATA_PATH"],
            PROJECT_DIR / "data" / "instagram_sample.csv",
        )
        self.assertEqual(namespace["clean_text"](None), "")
        self.assertEqual(namespace["clean_text"](123), "")

        upload = BytesIO(
            b'\xef\xbb\xbf{"data":{"results":[{"text":"  works  "},{"text":12},{"text":null}]}}'
        )
        upload.name = "nested.json"
        imported = namespace["load_xquik_export"](upload)
        self.assertEqual(imported["review_description"].tolist(), ["works"])

        sibling_upload = BytesIO(
            b'{"data":{"count":1},"results":[{"text":"fallback"}]}'
        )
        sibling_upload.name = "sibling.json"
        sibling_import = namespace["load_xquik_export"](sibling_upload)
        self.assertEqual(
            sibling_import["review_description"].tolist(),
            ["fallback"],
        )


if __name__ == "__main__":
    unittest.main()
