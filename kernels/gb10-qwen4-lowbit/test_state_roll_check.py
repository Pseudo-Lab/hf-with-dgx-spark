"""Independent checks for release counts, placement and incomplete steps."""

import unittest

import state_roll_check as probe


class TestStateRoll(unittest.TestCase):
    def test_replay_storage(self):
        config = {"up": "p8", "down": "p8"}
        key = "p3w8"
        row = {
            "calls": probe.panels.names(probe.roll.layout(config), True),
            "attention_grid": probe.panels.launches(True),
            "expert_grid": probe.roll.launches(config),
            "policy": key,
            "delta_grid": {"batch_delta8": 120},
            "extra_bytes": 95846404,
            "setup_ns": 1,
        }
        probe.config(row, config, key)
        for name, v in (
            ("extra_bytes", 0),
            ("delta_grid", {"batch_delta8": 119}),
            ("policy", "p4w8"),
            ("attention_grid", []),
            ("calls", []),
        ):
            with self.assertRaises(ValueError):
                probe.config(row | {name: v}, config, key)

    def test_release_and_move(self):
        gold = [{"tokens": 2} for _ in range(64)]
        steps = [[k % 32, k // 32, k // 32 + 1] for k in range(64)]
        data = {"proof": gold, "schedule": steps, "moves": []}
        probe.short(data, gold, False)
        rotated = data | {"moves": [[1, 32, 16, [[45, 21, 2]]]]}
        probe.short(rotated, gold, True)
        with self.assertRaises(ValueError):
            probe.short(rotated, gold, False)
        with self.assertRaises(ValueError):
            probe.short(data | {"moves": [[1, 32, 16, [[45, 21, 18]]]]}, gold, True)
        for slot, a, b in ([33, 1, 2], [21, 0, 1], [31, 1, 3]):
            with self.assertRaises(ValueError):
                probe.short(
                    data | {"schedule": steps[:-1] + [[slot, a, b]]}, gold, False
                )


if __name__ == "__main__":
    unittest.main()
