import copy
import json
import unittest

import verify


class Compatibility(unittest.TestCase):
    def test_controls(self):
        data = json.loads((verify.HERE / "controls.json").read_bytes())
        verify.check(data)
        for mutate in (
            lambda d: d["rows"].pop(),
            lambda d: d["rows"].reverse(),
            lambda d: d["rows"][1].__setitem__(4, "pass"),
            lambda d: d["rows"][0].__setitem__(2, 0),
            lambda d: d["rows"][20].__setitem__(4, "reject"),
            lambda d: d["rows"][-1].__setitem__(4, "pass"),
            lambda d: d.update(script="wrong"),
        ):
            d = copy.deepcopy(data)
            mutate(d)
            with self.assertRaises(ValueError):
                verify.check(d)


if __name__ == "__main__":
    unittest.main()
