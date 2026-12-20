"""Unit tests for verl/trainer/ppo/early_stopping.py.

The module is loaded straight from its file so neither verl nor torch is needed:
    python -m unittest tests/test_early_stopping.py   (or: pytest tests/test_early_stopping.py)
"""
import importlib.util
import json
import os
import unittest

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verl', 'trainer', 'ppo', 'early_stopping.py')
_spec = importlib.util.spec_from_file_location('early_stopping', _PATH)
es = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(es)


def val(nq, hp):
    return es.add_mean_test_score({'val/test_score/nq': nq, 'val/test_score/hotpotqa': hp})


class TestMeanScore(unittest.TestCase):

    def test_mean_of_all_data_sources(self):
        m = val(0.4, 0.2)
        self.assertAlmostEqual(m['val/test_score/mean'], 0.3)

    def test_mean_ignores_other_keys_and_is_idempotent(self):
        m = {'val/test_score/nq': 0.5, 'val/other': 100.0}
        es.add_mean_test_score(m)
        es.add_mean_test_score(m)  # existing mean must not be averaged in
        self.assertAlmostEqual(m['val/test_score/mean'], 0.5)

    def test_no_scores_no_mean(self):
        self.assertNotIn('val/test_score/mean', es.add_mean_test_score({'x': 1}))


class TestEarlyStopper(unittest.TestCase):

    def test_first_validation_is_best(self):
        s = es.EarlyStopper(patience=3)
        self.assertEqual(s.update(0, val(0.0, 0.0)), (True, False))
        self.assertEqual((s.best_step, s.best_score, s.bad_count), (0, 0.0, 0))

    def test_improvement_resets_bad_count(self):
        s = es.EarlyStopper(patience=3)
        s.update(0, val(0.2, 0.2))
        s.update(25, val(0.1, 0.1))
        s.update(50, val(0.1, 0.1))
        self.assertEqual(s.bad_count, 2)
        self.assertEqual(s.update(75, val(0.3, 0.3)), (True, False))
        self.assertEqual((s.best_step, s.bad_count), (75, 0))
        self.assertAlmostEqual(s.best_score, 0.3)

    def test_patience_stops_exactly_after_n_bad(self):
        s = es.EarlyStopper(patience=3)
        s.update(0, val(0.5, 0.5))
        self.assertEqual(s.update(25, val(0.4, 0.4)), (False, False))
        self.assertEqual(s.update(50, val(0.5, 0.5)), (False, False))  # equal is not an improvement
        self.assertEqual(s.update(75, val(0.1, 0.1)), (False, True))
        self.assertEqual((s.best_step, s.last_step, s.bad_count), (0, 75, 3))

    def test_patience_one(self):
        s = es.EarlyStopper(patience=1)
        s.update(0, val(0.5, 0.5))
        self.assertEqual(s.update(25, val(0.5, 0.5)), (False, True))

    def test_min_delta(self):
        s = es.EarlyStopper(patience=5, min_delta=0.05)
        s.update(0, val(0.50, 0.50))
        # +0.04 is within min_delta -> not an improvement, best unchanged
        self.assertEqual(s.update(25, val(0.54, 0.54)), (False, False))
        self.assertAlmostEqual(s.best_score, 0.50)
        self.assertEqual(s.bad_count, 1)
        # exactly +0.05 is still not strictly greater
        self.assertEqual(s.update(50, val(0.55, 0.55))[0], False)
        # +0.06 over best is
        self.assertEqual(s.update(75, val(0.56, 0.56)), (True, False))
        self.assertEqual((s.best_step, s.bad_count), (75, 0))

    def test_custom_metric_and_missing_metric(self):
        s = es.EarlyStopper(metric='val/test_score/nq', patience=2)
        s.update(0, val(0.1, 0.9))
        self.assertEqual(s.update(25, val(0.2, 0.0)), (True, False))
        with self.assertRaises(KeyError):
            s.update(50, {'val/test_score/hotpotqa': 0.1})

    def test_log_metrics_and_summary(self):
        s = es.EarlyStopper(patience=2)
        s.update(0, val(0.2, 0.4))
        s.update(25, val(0.1, 0.1))
        log = s.log_metrics()
        self.assertEqual(log['early_stop/best_step'], 0)
        self.assertEqual(log['early_stop/bad_count'], 1)
        self.assertAlmostEqual(log['early_stop/best_score'], 0.3)
        self.assertAlmostEqual(log['early_stop/last_score'], 0.1)

        summ = s.summary(stopped_early=True)
        json.dumps(summ)  # must be JSON serialisable
        self.assertEqual((summ['best_step'], summ['last_step'], summ['stopped_early']), (0, 25, True))
        self.assertEqual(set(summ['best']), {'val/test_score/nq', 'val/test_score/hotpotqa', 'val/test_score/mean'})
        self.assertAlmostEqual(summ['best']['val/test_score/hotpotqa'], 0.4)
        self.assertAlmostEqual(summ['last']['val/test_score/mean'], 0.1)

    def test_numpy_like_values_become_floats(self):
        class F(float):  # stands in for np.float64
            pass
        s = es.EarlyStopper()
        s.update(0, es.add_mean_test_score({'val/test_score/nq': F(0.25)}))
        self.assertIs(type(s.best_metrics['val/test_score/nq']), float)


if __name__ == '__main__':
    unittest.main()
