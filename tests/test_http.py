import unittest
from wideforge.http import Handler


class TestHTTP(unittest.TestCase):
    def test_import(self):
        self.assertTrue(callable(Handler))


if __name__ == "__main__":
    unittest.main()
