"""Unit tests for verl/utils/reward_score/qa_gate.py: invalid-action guide messages in responses.

qa_gate.py is loaded straight from its file, so neither verl nor torch is needed:
    python -m unittest tests/test_qa_gate.py
"""
import importlib.util
import os
import unittest

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verl', 'utils', 'reward_score', 'qa_gate.py')
_spec = importlib.util.spec_from_file_location('qa_gate', _PATH)
qa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qa)

# generation.py 의 _invalid_action_message() 가 만드는 문구를 글자 그대로 적었다 (search_mode 별 3가지)
HINTS = {
    'search': 'put the query between <search> and </search>',
    'search_hyde': 'put a hypothetical passage between <search_hyde> and </search_hyde>',
}


def guide(*allowed):
    hint = ', or '.join(HINTS[a] for a in allowed)
    return ('\nMy previous action is invalid. '
            f'If I want to search, I should {hint}. '
            'If I want to give the final answer, I should put the answer between <answer> and </answer>. '
            'Let me try again.\n')


ALL_GUIDES = [guide('search'), guide('search_hyde'), guide('search', 'search_hyde')]
INFO = '<information>Doc 1(Title: Paris) Paris is the capital of France.\n</information>'


class TestGuideConstants(unittest.TestCase):

    def test_guide_starts_and_ends_with_shared_constants(self):
        for g in ALL_GUIDES:
            self.assertTrue(g.startswith(qa.INVALID_ACTION_START))
            self.assertTrue(g.endswith(qa.INVALID_ACTION_END))

    def test_mask_keeps_length(self):
        for g in ALL_GUIDES:
            text = '<think>x</think>' + g
            masked, n = qa.mask_invalid_action_messages(text)
            self.assertEqual(n, 1)
            self.assertEqual(len(masked), len(text))
            self.assertNotIn('<search', masked)
            self.assertNotIn('<answer>', masked)


class TestParseWithGuide(unittest.TestCase):

    def test_guide_only_no_search_no_answer(self):
        for g in ALL_GUIDES:
            p = qa.parse_response('<think>hmm</think>bad action' + g + '<think>again</think>')
            self.assertEqual(p.n, 0)
            self.assertIsNone(p.answer)
            self.assertEqual(p.format_ok, 0)
            self.assertEqual(p.invalid_actions, 1)

    def test_real_answer_after_guide(self):
        g = guide('search', 'search_hyde')
        p = qa.parse_response('<think>a</think>oops' + g + '<think>b</think><answer> Paris </answer>')
        self.assertEqual(p.n, 0)
        self.assertEqual(p.answer, 'Paris')
        self.assertEqual(p.format_ok, 0)
        self.assertEqual(qa.em_check(p.answer, ['Paris']), 1)

    def test_guide_text_alone_is_masked_even_without_free_text(self):
        # 모델 텍스트 없이 안내문만 끼어 있어도 F=0
        r = f'<think>a</think><search> q </search>{INFO}' + guide('search') + '<think>b</think><answer> x </answer>'
        p = qa.parse_response(r)
        self.assertEqual(p.format_ok, 0)
        self.assertEqual(p.invalid_actions, 1)
        self.assertEqual([s.query for s in p.searches], ['q'])

    def test_real_searches_counted_and_close_count_uses_raw_text(self):
        g = guide('search', 'search_hyde')   # 원문에 </search>, </search_hyde> 가 하나씩 들어 있음
        r = (f'<think>a</think><search> first </search>{INFO}<think>b</think>junk' + g +
             f'<think>c</think><search_hyde> a passage </search_hyde>{INFO}<think>d</think><answer> Paris </answer>')
        p = qa.parse_response(r)
        self.assertEqual([(s.tag, s.query) for s in p.searches], [('search', 'first'), ('search_hyde', 'a passage')])
        # 두 번째 진짜 검색의 닫는 태그는 원문에서 4번째 (first, 안내문 2개, a passage)
        self.assertEqual([s.close_count for s in p.searches], [1, 4])
        self.assertEqual(p.invalid_actions, 1)
        self.assertEqual(p.format_ok, 0)
        self.assertEqual(p.answer, 'Paris')

    def test_two_guides(self):
        g = guide('search')
        p = qa.parse_response('<think>a</think>x' + g + 'y' + g + '<think>b</think>')
        self.assertEqual((p.n, p.invalid_actions, p.format_ok), (0, 2, 0))

    def test_truncated_guide_at_end(self):
        g = guide('search', 'search_hyde')
        cut = g[:g.index('</answer>') + 3]           # 응답 길이 제한으로 잘림
        p = qa.parse_response('<think>a</think>x' + cut)
        self.assertEqual((p.n, p.answer, p.format_ok, p.invalid_actions), (0, None, 0, 1))

    def test_no_guide_unchanged(self):
        r = f'<think>a</think><search> q </search>{INFO}<think>b</think><answer> Paris </answer>'
        p = qa.parse_response(r)
        self.assertEqual((p.n, p.answer, p.format_ok, p.invalid_actions), (1, 'Paris', 1, 0))


class TestMetricsNotInflated(unittest.TestCase):

    def test_summary_counts(self):
        cfg = qa.RewardConfig(variant='C')
        r = '<think>a</think>oops' + guide('search', 'search_hyde') + '<think>b</think><answer> Paris </answer>'
        res = qa.score_batch([r], [{'target': ['Paris']}], None, cfg)
        m = qa.summarize(res)
        self.assertEqual(m['reward/num_search_mean'], 0)
        self.assertEqual(m['reward/num_dup_mean'], 0)
        self.assertEqual(m['reward/hyde_ratio'], 0.0)
        self.assertEqual(m['reward/format_ok_mean'], 0)
        self.assertEqual(res[0].turn_costs, [])


if __name__ == '__main__':
    unittest.main()
