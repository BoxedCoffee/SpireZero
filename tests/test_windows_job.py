from __future__ import annotations

import ast
import pathlib
import sys
import unittest


class TestWindowsJob(unittest.TestCase):
    def test_windows_job_parses(self) -> None:
        src = pathlib.Path("spirezero/windows_job.py").read_text(encoding="utf-8")
        ast.parse(src)

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_windows_job_imports(self) -> None:
        from spirezero.windows_job import WindowsJob

        self.assertIsNotNone(WindowsJob)


if __name__ == "__main__":
    unittest.main()
