from __future__ import annotations

import tempfile
import unittest

from myrl.utils.state_store import (
    MAX_EVIDENCE_ITEMS,
    MAX_OPEN_QUESTIONS,
    SOURCE_SNIPPET_MAX_CHARS,
    SUMMARY_MAX_CHARS,
    StateValidationError,
    commit_state_snapshot,
    get_snapshot_path,
    get_state_file_path,
    initialize_workspace,
    load_current_state,
    load_snapshots,
)


class StateStoreTest(unittest.TestCase):
    def test_initialize_and_commit_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = initialize_workspace(
                state_root=tmpdir,
                data_source="searchR1_hotpotqa",
                qid="qid-123",
                request_id="req-123",
                question="Who wrote Hamlet?",
            )

            self.assertTrue(get_state_file_path(workspace).exists())
            self.assertTrue(get_snapshot_path(workspace, 0).exists())

            long_summary = "s" * (SUMMARY_MAX_CHARS + 50)
            long_snippet = "x" * (SOURCE_SNIPPET_MAX_CHARS + 25)
            snapshot = commit_state_snapshot(
                workspace,
                {
                    "summary": long_summary,
                    "candidate_answer": "Shakespeare",
                    "open_questions": [f"q{i}" for i in range(MAX_OPEN_QUESTIONS + 3)],
                    "evidence": [
                        {
                            "fact": f"fact-{i}",
                            "source_query": "hamlet author",
                            "source_title": "Hamlet",
                            "source_snippet": long_snippet,
                        }
                        for i in range(MAX_EVIDENCE_ITEMS + 4)
                    ],
                },
            )

            self.assertEqual(snapshot.step_index, 1)
            self.assertEqual(len(snapshot.summary), SUMMARY_MAX_CHARS)
            self.assertEqual(len(snapshot.open_questions), MAX_OPEN_QUESTIONS)
            self.assertEqual(len(snapshot.evidence), MAX_EVIDENCE_ITEMS)
            self.assertEqual(len(snapshot.evidence[0].source_snippet), SOURCE_SNIPPET_MAX_CHARS)

            current = load_current_state(workspace)
            self.assertEqual(current.step_index, 1)
            self.assertEqual(len(load_snapshots(workspace)), 2)

    def test_invalid_commit_payload_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = initialize_workspace(
                state_root=tmpdir,
                data_source="searchR1_hotpotqa",
                qid="qid-123",
                request_id="req-123",
                question="Who wrote Hamlet?",
            )
            with self.assertRaises(StateValidationError):
                commit_state_snapshot(
                    workspace,
                    {
                        "summary": "valid",
                        "candidate_answer": "",
                        "open_questions": [],
                        "evidence": 123,
                    },
                )

    def test_string_evidence_is_coerced(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = initialize_workspace(
                state_root=tmpdir,
                data_source="searchR1_hotpotqa",
                qid="qid-123",
                request_id="req-123",
                question="Who wrote Hamlet?",
            )
            snapshot = commit_state_snapshot(
                workspace,
                {
                    "summary": "Hamlet was written by Shakespeare.",
                    "candidate_answer": "William Shakespeare",
                    "open_questions": "none",
                    "evidence": ["Hamlet is a tragedy written by William Shakespeare."],
                },
            )
            self.assertEqual(snapshot.open_questions, ["none"])
            self.assertEqual(len(snapshot.evidence), 1)
            self.assertEqual(snapshot.evidence[0].fact, "Hamlet is a tragedy written by William Shakespeare.")


if __name__ == "__main__":
    unittest.main()
