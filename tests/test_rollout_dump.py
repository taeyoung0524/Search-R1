"""Unit tests for verl/trainer/ppo/rollout_dump.py (jsonl record + detail metrics).

qa_gate.py and rollout_dump.py are loaded straight from their files, so neither verl nor torch is needed:
    python -m unittest tests/test_rollout_dump.py
"""
import importlib.util
import json
import os
import tempfile
import unittest

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def _load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *parts))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qa_gate = _load('qa_gate', 'verl', 'utils', 'reward_score', 'qa_gate.py')
rd = _load('rollout_dump', 'verl', 'trainer', 'ppo', 'rollout_dump.py')

INFO = '<information>Doc 1(Title: Paris) Paris is the capital of France.\n</information>'

# (data_source, response, golden)
FAKE = [
    # 0: nq, <search> 만, 정답
    ('nq', f'<think>t</think><search> capital of France </search>{INFO}<think>t</think><answer> Paris </answer>',
     ['Paris']),
    # 1: nq, <search_hyde> 만, 오답
    ('nq', f'<think>t</think><search_hyde> Paris is the capital. </search_hyde>{INFO}<think>t</think>'
           f'<answer> Lyon </answer>', ['Paris']),
    # 2: hotpotqa, 섞어서 (search 1 + hyde 2), 정답
    ('hotpotqa', f'<think>t</think><search> a </search>{INFO}<think>t</think>'
                 f'<search_hyde> b c </search_hyde>{INFO}<think>t</think>'
                 f'<search_hyde> d e f </search_hyde>{INFO}<think>t</think><answer> the Paris </answer>',
     ['Paris']),
    # 3: hotpotqa, 검색 없음, 정답
    ('hotpotqa', '<think>t</think><answer> Paris </answer>', ['Paris']),
    # 4: nq, 형식 오류 (answer 없음, 검색 1회)
    ('nq', f'<think>t</think><search> q </search>{INFO} trailing', ['Paris']),
]

PROMPT = ('<|im_start|>user\nAnswer the question. For example, <answer> Beijing </answer>. '
          'Question: what is the capital of france?\n<|im_end|>\n<|im_start|>assistant\n')


def make_records(variant='A'):
    cfg = qa_gate.RewardConfig(variant=variant)
    gts = [{'target': g} for _, _, g in FAKE]
    results = qa_gate.score_batch([r for _, r, _ in FAKE], gts, None, cfg)
    recs = [rd.make_record(res, FAKE[i][1], FAKE[i][0], gts[i], PROMPT, row_index=10 + i, extra_index=i)
            for i, res in enumerate(results)]
    return results, recs


class TestQuestion(unittest.TestCase):

    def test_last_question_before_special_token(self):
        self.assertEqual(rd.extract_question(PROMPT), 'what is the capital of france?')

    def test_uses_last_question(self):
        self.assertEqual(rd.extract_question('Question: example\nQuestion: real one\n'), 'real one')

    def test_no_question(self):
        self.assertEqual(rd.extract_question('nothing here'), '')


class TestRecord(unittest.TestCase):

    def setUp(self):
        self.results, self.recs = make_records()

    def test_fields_of_mixed_response(self):
        r = self.recs[2]
        self.assertEqual(r['data_source'], 'hotpotqa')
        self.assertEqual(r['question'], 'what is the capital of france?')
        self.assertEqual(r['golden_answers'], ['Paris'])
        self.assertEqual(r['response'], FAKE[2][1])     # <information> 포함 전체
        self.assertIn('<information>', r['response'])
        self.assertEqual(r['actions'], [{'type': 'search', 'query': 'a'},
                                        {'type': 'search_hyde', 'query': 'b c'},
                                        {'type': 'search_hyde', 'query': 'd e f'}])
        self.assertEqual((r['num_search'], r['hyde_count'], r['search_count']), (3, 2, 1))
        self.assertEqual(r['answer'], 'the Paris')
        self.assertEqual((r['em'], r['format_ok'], r['F'], r['N']), (1, 1, 1, 3))
        self.assertEqual(r['row_index'], 12)
        self.assertEqual(r['extra_index'], 2)

    def test_reward_fields_match_qa_gate(self):
        for res, r in zip(self.results, self.recs):
            self.assertEqual(r['N_dup'], res.parsed.n_dup)
            self.assertAlmostEqual(r['outcome'], res.outcome)
            self.assertAlmostEqual(r['total'], res.total)

    def test_bad_format_and_no_answer(self):
        r = self.recs[4]
        self.assertEqual((r['format_ok'], r['em'], r['answer']), (0, 0, None))
        self.assertEqual(r['num_search'], 1)

    def test_gate_variant_costs(self):
        results, recs = make_records('dgate')
        self.assertAlmostEqual(recs[4]['outcome'], -0.1)                 # F=0 -> -lambda_f
        self.assertAlmostEqual(recs[1]['total'], 0.0)                    # F=1, EM=0 -> 0
        self.assertAlmostEqual(recs[2]['total'], 1 + sum(recs[2]['turn_costs']))

    def test_jsonl_line(self):
        recs = rd.with_index(self.recs, use_row_index=True)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'sub', 'val_step0.jsonl')
            rd.write_jsonl(path, recs)
            with open(path, encoding='utf-8') as f:
                lines = f.read().splitlines()
        self.assertEqual(len(lines), len(FAKE))
        row = json.loads(lines[0])
        self.assertEqual(list(row)[0], 'index')
        self.assertEqual(row['index'], 10)
        expected = {'index', 'data_source', 'question', 'golden_answers', 'response', 'actions', 'num_search',
                    'hyde_count', 'search_count', 'answer', 'em', 'format_ok', 'F', 'N', 'N_dup', 'outcome', 'total'}
        self.assertTrue(expected <= set(row))

    def test_train_index_uses_extra_info(self):
        recs = rd.with_index(self.recs, use_row_index=False)
        self.assertEqual([r['index'] for r in recs], [0, 1, 2, 3, 4])

    def test_invalid_action_guide(self):
        guide = ('\nMy previous action is invalid. If I want to search, I should put the query between '
                 '<search> and </search>. If I want to give the final answer, I should put the answer between '
                 '<answer> and </answer>. Let me try again.\n')
        resp = '<think>a</think>oops' + guide + '<think>b</think><answer> Paris </answer>'
        res = qa_gate.score_batch([resp], [{'target': ['Paris']}], None, qa_gate.RewardConfig())[0]
        r = rd.make_record(res, resp, 'nq', {'target': ['Paris']}, PROMPT)
        self.assertEqual((r['invalid_actions'], r['format_ok'], r['num_search'], r['actions']), (1, 0, 0, []))
        self.assertEqual((r['answer'], r['em']), ('Paris', 1))
        self.assertEqual(r['response'], resp)        # 저장하는 응답은 원문 그대로
        self.assertEqual(rd.detail_metrics([r]), {'reward/em/no_search': 1.0, 'reward/combo_ratio/no_search': 1.0})
        self.assertEqual(self.recs[0]['invalid_actions'], 0)

    def test_numpy_like_values_are_converted(self):
        class Arr(list):
            def tolist(self):
                return list(self)
        r = rd.make_record(self.results[0], FAKE[0][1], 'nq', {'target': Arr(['Paris', 'paris'])}, PROMPT)
        self.assertEqual(r['golden_answers'], ['Paris', 'paris'])
        json.dumps(r)


class TestDetailMetrics(unittest.TestCase):

    def test_values(self):
        _, recs = make_records()
        m = rd.detail_metrics(recs)
        # nq: 검색한 응답 0(0/1), 1(1/1), 4(0/1) -> 1/3 ; hotpotqa: 2(2/3) 만 (3 은 검색 0회라 제외)
        self.assertAlmostEqual(m['reward/hyde_ratio/nq'], 1 / 3)
        self.assertAlmostEqual(m['reward/hyde_ratio/hotpotqa'], 2 / 3)
        # 조합: only_search {0:1, 4:0}, only_hyde {1:0}, mixed {2:1}, no_search {3:1}
        self.assertAlmostEqual(m['reward/em/only_search'], 0.5)
        self.assertAlmostEqual(m['reward/em/only_hyde'], 0.0)
        self.assertAlmostEqual(m['reward/em/mixed'], 1.0)
        self.assertAlmostEqual(m['reward/em/no_search'], 1.0)
        self.assertAlmostEqual(m['reward/combo_ratio/only_search'], 0.4)
        self.assertAlmostEqual(m['reward/combo_ratio/only_hyde'], 0.2)
        self.assertAlmostEqual(m['reward/combo_ratio/mixed'], 0.2)
        self.assertAlmostEqual(m['reward/combo_ratio/no_search'], 0.2)
        self.assertAlmostEqual(sum(v for k, v in m.items() if 'combo_ratio' in k), 1.0)

    def test_missing_groups_are_omitted(self):
        _, recs = make_records()
        m = rd.detail_metrics([recs[0], recs[3]], prefix='val/')   # nq only_search, hotpotqa no_search
        self.assertIn('val/reward/hyde_ratio/nq', m)
        self.assertNotIn('val/reward/hyde_ratio/hotpotqa', m)      # hotpotqa 는 검색한 응답이 없음
        self.assertNotIn('val/reward/em/only_hyde', m)
        self.assertNotIn('val/reward/em/mixed', m)
        self.assertNotIn('val/reward/combo_ratio/mixed', m)
        self.assertTrue(all(k.startswith('val/') for k in m))

    def test_empty(self):
        self.assertEqual(rd.detail_metrics([]), {})


if __name__ == '__main__':
    unittest.main()
