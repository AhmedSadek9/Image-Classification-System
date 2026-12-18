import sys, tempfile, unittest, json
from pathlib import Path
from io import BytesIO
from PIL import Image
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_loader import MODEL_NAMES, WEIGHTS, MODEL_PATHS, checkpoint_stamp, load_labels, requested_models, ENSEMBLE
from inference import decode_image, weighted_vote, top_predictions, validate_probs

class Utilities(unittest.TestCase):
    def test_vote(self):
        p = {n: np.eye(104)[i] for i, n in enumerate(MODEL_NAMES)}
        out = weighted_vote(p)
        np.testing.assert_allclose(out[:4], list(WEIGHTS.values()))
        self.assertAlmostEqual(out.sum(), 1)
        self.assertEqual(top_predictions(out, list(map(str, range(104))))[0]["class_id"], 0)
    def test_invalid_probability(self):
        for p in (np.ones(104), np.zeros(103), np.full(104,np.nan)):
            with self.assertRaises(ValueError):
                validate_probs(p)
        with self.assertRaises(ValueError):
            weighted_vote({})
    def test_decode(self):
        b = BytesIO()
        Image.new("RGBA",(20,10),(220,40,4,128)).save(b,format="PNG")
        im = decode_image(b.getvalue())
        self.assertEqual((im.mode, im.size), ("RGB",(20,10)))
        with self.assertRaises(Exception):
            decode_image(b"not an image")
    def test_labels_and_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "Shared_Data_Pipeline/shared/idx_to_class.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({str(i): f"flower {i}" for i in reversed(range(104))}))
            self.assertEqual(load_labels(root)[53], "flower 53")
            c = root / MODEL_PATHS["ResNet50"]
            c.parent.mkdir(parents=True)
            c.write_text("version https://git-lfs.github.com/spec/v1")
            with self.assertRaises(ValueError):
                checkpoint_stamp(root, "ResNet50")
    def test_names(self):
        self.assertEqual(requested_models(ENSEMBLE), MODEL_NAMES)
        self.assertEqual(requested_models("ResNet50"), ("ResNet50",))

if __name__ == "__main__":
    unittest.main()
