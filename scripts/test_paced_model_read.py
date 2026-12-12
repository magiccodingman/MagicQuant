"""Exercise model-inode isolation and direct-read pacing on Linux."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("cc") and shutil.which("dd"),
                     "requires Linux, cc and dd")
class PacingTests(unittest.TestCase):
    def test_direct_read_cap_and_buffered_fallback(self):
        source = Path(__file__).parent / "operations" / "paced_model_read.c"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            library = root / "pace.so"
            target = root / "target"
            other = root / "other"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                            str(source), "-o", str(library), "-ldl", "-pthread"], check=True)
            for path in (target, other):
                with path.open("wb") as out:
                    out.truncate(2 * 1024**2)
            def read(path, direct=False, env=None):
                args = ["dd", f"if={path}", "of=/dev/null", "bs=1M", "status=none"]
                if direct:
                    args.append("iflag=direct")
                return subprocess.run(args, env=env, text=True, capture_output=True, timeout=15)

            env = dict(os.environ, LD_PRELOAD=str(library), MQ_PACED_READ_FILE=str(target),
                       MQ_PACED_READ_MIB="4")
            failed = read(target, env=env)
            self.assertEqual(failed.returncode, 78)
            self.assertIn("unexpected non-direct model read", failed.stderr)
            control = read(other, env=env)
            self.assertEqual(control.returncode, 0, control.stderr)
            self.assertNotIn("paced-read:", control.stderr)

            if read(target, direct=True).returncode:
                self.skipTest("temporary filesystem did not support direct I/O")
            start = time.monotonic()
            paced = read(target, direct=True, env=env)
            self.assertEqual(paced.returncode, 0, paced.stderr)
            self.assertIn("verified O_DIRECT", paced.stderr)
            self.assertGreaterEqual(time.monotonic() - start, 0.48)

            listing = root / "selected-model-files"
            listing.write_text(f"{target}\n{other}\n")
            env.pop("MQ_PACED_READ_FILE")
            env["MQ_PACED_READ_FILE_LIST"] = str(listing)
            for path in (target, other):
                self.assertEqual(read(path, env=env).returncode, 78)
            start = time.monotonic()
            paced = read(other, direct=True, env=env)
            self.assertEqual(paced.returncode, 0, paced.stderr)
            self.assertGreaterEqual(time.monotonic() - start, 0.48)



if __name__ == "__main__":
    unittest.main()
