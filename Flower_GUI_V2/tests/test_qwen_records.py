"""Synthetic records validate the integrity checks, not actual Qwen predictions."""
import csv
from pathlib import Path
import sys, tempfile, unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_records import load_qwen_records, qwen_summary

class QwenRecords(unittest.TestCase):
    def test_complete_and_rejected_mismatch(self):
        labels = [f"flower {i}" for i in range(104)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "Shared_Data_Pipeline/shared/test.csv"
            saved = root / "Hana_QwenVL/results/qwen_vl/test/test_predictions.csv"
            manifest.parent.mkdir(parents=True)
            saved.parent.mkdir(parents=True)
            data = []
            with manifest.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["image_id","class_id"])
                writer.writeheader()
                for i in range(3712):
                    image_id = f"test/{i%104}/{i}.png"
                    true_id = i%104
                    pred = true_id if i < 1967 else -1 if i < 1975 else (true_id + 1)%104
                    writer.writerow({"image_id":image_id,"class_id":true_id})
                    data.append({"split":"test","image_id":image_id,"true_class_id":true_id,"true_label":labels[true_id],
                                 "predicted_class_id":pred,"predicted_label":labels[pred] if pred != -1 else "INVALID",
                                 "correct":str(pred == true_id),"invalid":str(pred == -1),"inference_seconds":"1.0",
                                 "prompt_type":"class_constrained","raw_response":"example"})
            def write():
                with saved.open("w",newline="") as f:
                    writer=csv.DictWriter(f, fieldnames=list(data[0]))
                    writer.writeheader()
                    writer.writerows(data)
            write()
            self.assertEqual(qwen_summary(load_qwen_records(root,labels)),{"samples":3712,"correct":1967,"invalid":8})
            data[0]["predicted_label"]="wrong"
            write()
            with self.assertRaises(ValueError):
                load_qwen_records(root,labels)

if __name__ == "__main__":
    unittest.main()
