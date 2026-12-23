import importlib.util
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "train_cell_classifier", Path(__file__).with_name("train_cell_classifier.py"))
tcc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcc)


class LabelTests(unittest.TestCase):
    def test_marks_are_canonicalised(self):
        for raw, want in (("yes", "Yes"), ("N", "No"), ("no.", None), ("", ""), (None, "")):
            self.assertEqual(tcc.label_for("seeking_work", raw), want, raw)

    def test_near_miss_reads_are_not_labels(self):
        # normalise_mark would snap these one-edit reads; training must not trust them.
        self.assertIsNone(tcc.label_for("class_of_worker", "OW"))
        self.assertIsNone(tcc.label_for("sex", "|"))

    def test_grades(self):
        for raw, want in (("H4", "H-4"), ("c-1", "C-1"), ("8", "8"), ("H-7", None), ("12", None)):
            self.assertEqual(tcc.label_for("highest_grade_completed", raw), want, raw)

    def test_relationship_other_bucket(self):
        self.assertEqual(tcc.label_for("relationship_to_head", "wife"), "Wife")
        self.assertEqual(tcc.label_for("relationship_to_head", "Hired man"), tcc.OTHER)
        self.assertIsNone(tcc.label_for("relationship_to_head", "|"))

    def test_free_text_columns_are_not_covered(self):
        for col in ("name", "occupation", "age_at_last_birthday"):
            self.assertIsNone(tcc.vocabulary(col))

    def test_every_label_is_in_vocabulary(self):
        for col in ("sex", "lives_on_farm", "class_of_worker", "marital_status"):
            for v in tcc.vocabulary(col):
                self.assertEqual(tcc.label_for(col, v), v)


if __name__ == "__main__":
    unittest.main()
