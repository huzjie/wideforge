import unittest
from wideforge.registry import Registry


class TestRegistry(unittest.TestCase):
    def test_register_get(self):
        reg = Registry("test")

        @reg.register("hello")
        def _fn():
            return 42

        self.assertEqual(reg.get("hello")(), 42)
        self.assertIn("hello", reg)

    def test_missing(self):
        reg = Registry("test")
        with self.assertRaises(KeyError):
            reg.get("nope")


if __name__ == "__main__":
    unittest.main()
