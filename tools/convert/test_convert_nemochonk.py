"""NemoChonk converter metadata that the in-engine Pixtral reader depends on."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint_nemochonk as ck  # noqa: E402


def params():
    return {
        "dim": 3072,
        "vision_encoder": {
            "image_size": 1540, "patch_size": 14, "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 30, "num_attention_heads": 16, "spatial_merge_size": 2, "num_channels": 3,
            "rope_theta": 10000.0, "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
        },
    }


class VisionMetadata(unittest.TestCase):
    def test_the_pixtral_processor_constants_are_written(self):
        kv = ck.vision_gguf_kv(params(), "test")
        self.assertEqual(kv["clip.projector_type"], ("string", "nemochonk_patch_merge"))
        self.assertEqual(kv["clip.vision.attention.layer_norm_epsilon"], ("f32", 1e-5))
        self.assertEqual(kv["clip.vision.rope.freq_base"], ("f32", 10000.0))
        self.assertEqual(kv["clip.vision.image_mean"], ("array:f32", [0.48145466, 0.4578275, 0.40821073]))
        self.assertEqual(kv["clip.vision.image_std"], ("array:f32", [0.26862954, 0.26130258, 0.27577711]))

    def test_the_prompt_token_ids_are_written(self):
        kv = ck.vision_gguf_kv(params(), "test")
        self.assertEqual(kv["nemochonk.vision.image_token_id"], ("u32", 10))
        self.assertEqual(kv["nemochonk.vision.image_break_token_id"], ("u32", 12))
        self.assertEqual(kv["nemochonk.vision.image_end_token_id"], ("u32", 13))


if __name__ == "__main__":
    unittest.main()
