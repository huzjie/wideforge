import unittest
import os
import tempfile
from wideforge.config import load_config, _parse_scalar, config_to_arch


class TestConfig(unittest.TestCase):
    def test_scalar(self):
        self.assertEqual(_parse_scalar("true"), True)
        self.assertEqual(_parse_scalar("123"), 123)
        self.assertEqual(_parse_scalar("1.5"), 1.5)
        self.assertEqual(_parse_scalar('"abc"'), "abc")
        self.assertEqual(_parse_scalar("[1, 2, 3]"), [1, 2, 3])

    def test_load_yaml(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "c.yaml")
        with open(p, "w", encoding="utf-8") as f:
            f.write("arch:\n  name: test\n  n_layers: 45\n  hidden_size: 4096\n")
        cfg = load_config(p)
        self.assertEqual(cfg["arch"]["n_layers"], 45)

    def test_config_to_arch(self):
        arch = config_to_arch({"name": "x", "n_layers": 45, "hidden_size": 4096})
        self.assertEqual(arch.n_layers, 45)
        self.assertEqual(arch.hidden_size, 4096)


if __name__ == "__main__":
    unittest.main()
