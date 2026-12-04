"""Testes das combinações de resolução e compressão JPEG."""

import unittest

from PIL import Image

from src.degradations import (
    DegradationScenario,
    ORIGINAL_SCENARIO,
    apply_degradation,
    build_evaluation_scenarios,
)


class DegradationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (256, 256), color=(120, 80, 40))

    def test_protocol_has_original_plus_nine_scenarios(self) -> None:
        scenarios = build_evaluation_scenarios()
        self.assertEqual(len(scenarios), 10)
        self.assertEqual(scenarios[0], ORIGINAL_SCENARIO)

    def test_degraded_image_has_requested_resolution(self) -> None:
        scenario = DegradationScenario("r64_q50", 64, 50)
        result = apply_degradation(self.image, scenario)
        self.assertEqual(result.size, (64, 64))
        self.assertEqual(result.mode, "RGB")

    def test_original_scenario_does_not_recompress(self) -> None:
        result = apply_degradation(self.image, ORIGINAL_SCENARIO)
        self.assertEqual(result.size, self.image.size)
        self.assertEqual(result.tobytes(), self.image.tobytes())


if __name__ == "__main__":
    unittest.main()

