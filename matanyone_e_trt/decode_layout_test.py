"""CPU-only parser tests: python -m matanyone_e_trt.decode_layout_test."""
import unittest

from matanyone_e_trt.decode_layout import audit


def tensor(name, dims=None, desc="Row major FP16"):
    return {"Name": name, "Dimensions": dims or [1, 32, 2160, 3840], "Format/Datatype": desc}


def layer(name, kind, src, dst):
    return {"Name": name, "LayerType": kind, "Inputs": src, "Outputs": dst}


class DecodeLayoutTests(unittest.TestCase):
    def setUp(self):
        self.reformat = "Reformatting CopyNode for Input Tensor to MaeAlphaHead"
        self.graph = {"Layers": [
            layer("MaeSkipUp", "PluginV2", [tensor("src")], [tensor("a")]),
            layer(self.reformat, "Reformat", [tensor("a")], [tensor("b", desc="Half HWC8")]),
            layer("Conv", "Convolution", [tensor("b")], [tensor("c")]),
            layer("MaeAlphaHead", "PluginV2", [tensor("c")], [tensor("d")]),
            layer("output reorder", "Reformat", [tensor("d")], [tensor("output", [1, 1, -1, 3840])]),
        ]}

    def test_path_sizes_and_profile(self):
        report = audit(self.graph, [{"name": self.reformat, "averageMs": 0.75}])
        self.assertEqual(report["connected_path_layers"], 4)
        self.assertEqual(report["alpha_layer_matches"], ["MaeAlphaHead"])
        internal, external = report["candidates"]
        self.assertTrue(internal["in_skip_to_alpha_path"])
        self.assertEqual(internal["logical_read_write_bytes"], 4 * 32 * 2160 * 3840)
        self.assertEqual(internal["trtexec_average_ms"], 0.75)
        self.assertEqual(internal["downstream"], ["Conv"])
        self.assertIsNone(external["logical_read_write_bytes"])
        self.assertFalse(external["in_skip_to_alpha_path"])

    def test_missing_anchors_and_ambiguous_timing(self):
        profile = [{"name": self.reformat, "averageMs": 1}] * 2
        report = audit(self.graph, profile, start="not-a-layer")
        self.assertEqual(report["connected_path_layers"], 0)
        self.assertEqual(len(report["candidates"]), 2)
        self.assertTrue(all(r["trtexec_average_ms"] is None for r in report["candidates"]))
        self.assertTrue(all(r["in_skip_to_alpha_path"] is None for r in report["candidates"]))

    def test_missing_detailed_information(self):
        with self.assertRaisesRegex(ValueError, "DETAILED"):
            audit({"Layers": ["Conv", "Reformat"]})
        with self.assertRaisesRegex(ValueError, "DETAILED"):
            audit({"Layers": [{"Name": "Conv"}]})


if __name__ == "__main__":
    unittest.main()
