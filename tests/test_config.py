import unittest
from predict import load_config


class ConfigTests(unittest.TestCase):
    def test_release_settings(self):
        config = load_config()
        self.assertEqual(config["imgsz"], 800)
        self.assertEqual(config["thresholds"], {"Helmet": 0.45, "No_Helmet": 0.4})
        self.assertEqual(len(config["weight_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
