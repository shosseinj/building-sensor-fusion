import unittest
from study import *


class Tests(unittest.TestCase):
    def setUp(self):
        data = pd.read_csv(HERE / "rooms.csv").values
        self.test = data[-N:]
        self.cal = calibrate(data[:-N])

    def test_gap(self):
        x, bad = inject(self.test, 1, "dropout")
        est, flags = fuse(x, self.cal)
        self.assertTrue(flags[bad].all() and np.isfinite(est).all())

    def test_causal(self):
        x, _ = inject(self.test, 1, "step")
        np.testing.assert_allclose(fuse(x, self.cal)[:, :220], fuse(x[:220], self.cal))

    def test_alarm(self):
        x, bad = inject(self.test, 4, "frozen")
        self.assertGreater(fuse(x, self.cal)[1, bad].mean(), 0.95)

    def test_unchanged_reference(self):
        ref = self.test.copy()
        for event in FAULTS:
            inject(self.test, 2, event)
        np.testing.assert_array_equal(ref, self.test)
