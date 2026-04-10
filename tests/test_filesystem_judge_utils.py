from __future__ import annotations

import unittest

from myrl.reward.filesystem_judge_utils import (
    JudgeProtocolError,
    build_token_level_rewards,
    compute_delta_scores,
    find_commit_state_reward_positions,
    parse_judge_result,
)


class FilesystemJudgeUtilsTest(unittest.TestCase):
    def test_parse_judge_result_accepts_fenced_json(self) -> None:
        result = parse_judge_result("""```json\n{"score": 0.75, "reason": "grounded"}\n```""")
        self.assertEqual(result.score, 0.75)
        self.assertEqual(result.reason, "grounded")

    def test_parse_judge_result_rejects_out_of_range_score(self) -> None:
        with self.assertRaises(JudgeProtocolError):
            parse_judge_result('{"score": 1.5, "reason": "bad"}')

    def test_compute_delta_scores_preserves_negative_steps(self) -> None:
        self.assertEqual(compute_delta_scores([0.1, 0.6, 0.2]), [0.5, -0.39999999999999997])

    def test_find_commit_state_reward_positions(self) -> None:
        token_strings = [
            "<|im_start|>assistant\n",
            "<tool_call>",
            '{"name":"search","arguments":{"query_list":["hamlet author"]}}',
            "</tool_call>",
            "<|im_end|>",
            "\n<tool_call>",
            '{"name":"commit_state","arguments":{"summary":"s","candidate_answer":"","open_questions":[],"evidence":[]}}',
            "</tool_call>",
            "<|im_end|>",
            "\n",
        ]
        self.assertEqual(find_commit_state_reward_positions(token_strings), [8])

    def test_build_token_level_rewards_applies_terminal_correction(self) -> None:
        rewards = build_token_level_rewards(
            valid_response_length=6,
            commit_positions=[2, 4],
            delta_scores=[0.5, -0.1],
            main_reward=1.0,
            process_reward_weight=0.2,
            judge_terminal_correction=True,
            final_judge_score=0.7,
        )
        self.assertAlmostEqual(rewards[2], 0.1)
        self.assertAlmostEqual(rewards[4], -0.02)
        self.assertAlmostEqual(rewards[-1], 0.86)


if __name__ == "__main__":
    unittest.main()
