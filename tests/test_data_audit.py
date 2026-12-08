import json
import tempfile
import unittest
from pathlib import Path

from src.data_audit import audit, compare, fingerprint, normalize


class DataAuditTest(unittest.TestCase):
    def test_normalize_preserves_patch_case(self):
        self.assertEqual(normalize(" A\r\nB  ", code=True), "A\nB")
        self.assertNotEqual(normalize("Fix A", code=True), normalize("fix A", code=True))

    def test_open_swe_messages_are_used_as_task_text(self):
        row = {
            "instance_id": "org/repo-1",
            "repo": "https://github.com/org/repo.git",
            "messages": [{"role": "user", "content": "Fix the bug"}],
        }
        result = fingerprint(row)
        self.assertEqual(result["repo"], "org/repo")
        self.assertIn('"fix the bug"', result["task_text"])

    def test_nested_fields_are_canonicalized(self):
        first = {"messages": [{"role": "user", "content": "same"}]}
        second = {"messages": [{"content": "same", "role": "user"}]}
        self.assertEqual(fingerprint(first)["fingerprint"], fingerprint(second)["fingerprint"])

    def test_audit_counts_duplicates_and_unidentifiable_rows(self):
        rows = [
            {"repo": "org/repo", "instance_id": "1", "model_patch": "Fix()"},
            {"repo": "org/repo", "instance_id": "1", "model_patch": "Fix()"},
            {},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            result = audit(path)
        self.assertEqual(result["rows"], 3)
        self.assertEqual(result["duplicate_rows"], 1)
        self.assertEqual(result["unidentifiable_rows"], 1)
        self.assertEqual(result["field_duplicate_rows"]["patch"], 1)

    def test_compare_flags_any_shared_leakage_key(self):
        left_rows = [
            {"repo": "org/repo", "instance_id": "train-1", "model_patch": "A()"},
            {"repo": "other/repo", "instance_id": "test-2", "model_patch": "B()"},
            {},
        ]
        right_rows = [
            {"repo": "org/repo", "instance_id": "test-1", "model_patch": "Different()"},
            {"repo": "heldout/repo", "instance_id": "test-2", "model_patch": "B()"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            left = Path(directory) / "train.jsonl"
            right = Path(directory) / "test.jsonl"
            left.write_text("\n".join(json.dumps(row) for row in left_rows), encoding="utf-8")
            right.write_text("\n".join(json.dumps(row) for row in right_rows), encoding="utf-8")
            result = compare(left, right)
        self.assertEqual(result["overlapping_left_rows"], 2)
        self.assertEqual(result["field_overlap_rows"]["repo"], 1)
        self.assertEqual(result["field_overlap_rows"]["task"], 1)
        self.assertEqual(result["field_overlap_rows"]["patch"], 1)
        self.assertEqual(result["unidentifiable_left_rows"], 1)

    def test_malformed_jsonl_reports_file_and_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.jsonl"
            path.write_text('{"repo": "org/repo"}\nnot-json\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"broken\.jsonl:2: invalid JSONL record"):
                audit(path)


if __name__ == "__main__":
    unittest.main()
