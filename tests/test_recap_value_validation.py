import numpy as np
import pytest

from tools.recap.value_validation import metrics, attach_advantages, checkpoint_diagnostics, write_csv
from tools.recap.render_value_review import intervals


def test_csv_preserves_optional_chunk_fields(tmp_path):
    import csv

    path = tmp_path / "predictions.csv"
    write_csv(path, [dict(frame=0), dict(frame=1, advantage_positive=True)])
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [dict(frame="0", advantage_positive=""),
                    dict(frame="1", advantage_positive="True")]


def test_value_review_metrics_and_baseline_errors():
    score = metrics([-1., -.5, 0.], [-.5, -.5, -.5])
    assert score["mae"] == pytest.approx(1 / 3)
    assert score["rmse"] == pytest.approx(np.sqrt(1 / 6))
    assert score["r2"] == pytest.approx(0.)
    assert score["bias"] == pytest.approx(0.)
    assert metrics([0., 0.], [0., 0.])["r2"] is None


@pytest.mark.parametrize("target,prediction", [([], []), ([0], [0, 1]), ([np.nan], [0]), ([0], [np.inf])])
def test_value_review_rejects_invalid_predictions(target, prediction):
    with pytest.raises(ValueError):
        metrics(target, prediction)


def test_human_segment_shading_retains_clutch_gaps_and_endpoints():
    assert intervals([True, True, False, True, False, True]) == [(0, 2), (3, 4), (5, 6)]
    assert intervals([False, False]) == []
    assert intervals([True, True]) == [(0, 2)]


@pytest.mark.parametrize("penalty", [0., -10.])
def test_exact_nstep_rewards_and_terminal_bootstrap(penalty):
    # Exact observed returns produce zero TD residual for either outcome. Zero
    # is therefore not a ground-truth label for the quality of every action.
    rows = [dict(episode=0, frame=f, length=4, target=(penalty - 3 + f) / 10,
                 prediction=(penalty - 3 + f) / 10, primary=True, chunk_admissible=True)
            for f in range(4)]
    audited = attach_advantages(rows, 2)
    assert [r["advantage"] for r in audited] == pytest.approx([0.] * 4)
    assert audited[-1]["value_next"] == 0
    assert audited[-1]["next_frame"] is None
    assert audited[0]["reward_sum"] == pytest.approx(-.2)


def test_nstep_audit_does_not_interpolate_missing_next_states():
    rows = [dict(episode=0, frame=0, length=100, target=-1., prediction=-.5,
                 primary=True, chunk_admissible=True)]
    with pytest.raises(ValueError, match="exact next-state"):
        attach_advantages(rows, 50)


def test_calibration_balances_outcomes_and_checks_terminal_gap():
    rows = [dict(episode=i, success=True, frame=1, length=2, target=0., prediction=-.1)
            for i in range(3)]
    rows.append(dict(episode=3, success=False, frame=1, length=2, target=-.8, prediction=-.6))
    score = checkpoint_diagnostics(rows)
    assert score["balanced_terminal_mae"] == pytest.approx(.15)
    assert score["balanced_selection_score"] == pytest.approx(.15)
    assert score["terminal_gap_ratio"] == pytest.approx(.5 / .8)
