"""Early stopping on validation score.

Pure Python (no torch / verl imports) so it can be unit-tested on its own.
"""

TEST_SCORE_PREFIX = 'val/test_score/'
MEAN_KEY = TEST_SCORE_PREFIX + 'mean'


def add_mean_test_score(metric_dict):
    """Add val/test_score/mean: the mean of every val/test_score/<data_source> value."""
    scores = [float(v) for k, v in metric_dict.items() if k.startswith(TEST_SCORE_PREFIX) and k != MEAN_KEY]
    if scores:
        metric_dict[MEAN_KEY] = sum(scores) / len(scores)
    return metric_dict


def test_scores(metric_dict):
    """Only the val/test_score/* entries, as plain floats (JSON friendly)."""
    return {k: float(v) for k, v in metric_dict.items() if k.startswith(TEST_SCORE_PREFIX)}


class EarlyStopper:
    """Tracks the best validation score; higher is better.

    update() returns (improved, should_stop):
      - score > best + min_delta  -> new best, bad_count = 0
      - otherwise                 -> bad_count += 1; stop once bad_count >= patience
    """

    def __init__(self, metric=MEAN_KEY, patience=3, min_delta=0.0):
        self.metric = metric
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_score = None
        self.best_step = None
        self.best_metrics = {}
        self.last_score = None
        self.last_step = None
        self.last_metrics = {}
        self.bad_count = 0

    def update(self, step, metric_dict):
        if self.metric not in metric_dict:
            raise KeyError(f'early stopping metric {self.metric!r} not in validation metrics: {sorted(metric_dict)}')
        score = float(metric_dict[self.metric])
        self.last_score = score
        self.last_step = step
        self.last_metrics = test_scores(metric_dict)

        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_step = step
            self.best_metrics = dict(self.last_metrics)
            self.bad_count = 0
            return True, False

        self.bad_count += 1
        return False, self.bad_count >= self.patience

    def log_metrics(self):
        return {
            'early_stop/best_score': self.best_score,
            'early_stop/best_step': self.best_step,
            'early_stop/last_score': self.last_score,
            'early_stop/bad_count': self.bad_count,
        }

    def summary(self, stopped_early):
        return {
            'metric': self.metric,
            'best_step': self.best_step,
            'best': self.best_metrics,
            'last_step': self.last_step,
            'last': self.last_metrics,
            'stopped_early': bool(stopped_early),
        }
