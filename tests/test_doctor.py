import unittest
from wideforge.doctor import run_doctor


class TestDoctor(unittest.TestCase):
    def test_doctor_runs(self):
        out = run_doctor()
        self.assertIn("doctor OK", out)


if __name__ == "__main__":
    unittest.main()
