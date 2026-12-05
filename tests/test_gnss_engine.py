import unittest
from scripts.gps_l1_ca_engine import run_gnss_acquisition_and_tracking

class TestGnssL1Engine(unittest.TestCase):
    def test_four_satellite_acquisition_and_zero_error_lock(self):
        rep = run_gnss_acquisition_and_tracking()
        self.assertEqual(rep["satellites_acquired"], 4)
        self.assertEqual([s["prn"] for s in rep["acquired_channels"]], [3, 14, 22, 29])
        for s in rep["acquired_channels"]:
            self.assertEqual(s["doppler_error_hz"], 0.0)
            self.assertEqual(s["code_error_chips"], 0.0)
        self.assertEqual(rep["prn03_nav_bits_decoded"], [1, -1])

if __name__ == "__main__":
    unittest.main()
