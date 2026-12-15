"""ReplayDialog.outcome: only a fully completed replay counts as a normal end."""
import queue
from unittest.mock import Mock

import pytest

from bimanual_vla.collection.replay_gui import ReplayDialog

COMPLETED = {'state': 'completed'}
STOPPED = {'state': 'stopped', 'stop_errors': []}
FAILED = {'state': 'failed', 'error': 'preflight rejected'}
HOLDING = {'state': 'holding_after_failure', 'stop_errors': []}


def _dialog():
    # Bypass __init__ so no Tk window is created; poll() only needs these.
    dialog = ReplayDialog.__new__(ReplayDialog)
    dialog.window = Mock()
    dialog.window.winfo_exists.return_value = True
    dialog.events = queue.Queue()
    dialog.progress = {}
    dialog.status = Mock()
    dialog.refresh = Mock()
    dialog.worker = None
    dialog.activity_changed = Mock()
    dialog.activity_reported = True
    dialog.outcome = None
    return dialog


@pytest.mark.parametrize('events, outcome', [
    ([COMPLETED], 'completed'),
    ([STOPPED], 'stopped'),
    ([FAILED], 'failed'),
    ([HOLDING], 'failed'),
    ([HOLDING, STOPPED], 'failed'),
    ([FAILED, COMPLETED], 'failed'),
    ([STOPPED, COMPLETED], 'stopped'),
    ([], None),
])
def test_poll_records_final_outcome_before_reporting_inactive(events, outcome):
    dialog = _dialog()
    seen = []
    # The GUI reads outcome inside activity_changed(False); it must already be set.
    dialog.activity_changed.side_effect = lambda active: seen.append((active, dialog.outcome))
    for event in [*events, {'state': 'worker_done'}]:
        dialog.events.put(event)
    dialog.poll()
    assert dialog.outcome == outcome
    assert seen == [(False, outcome)]


def test_outcome_is_cleared_for_each_new_poll_cycle_only_by_start():
    dialog = _dialog()
    dialog.events.put(COMPLETED)
    dialog.poll()
    assert dialog.outcome == 'completed'
    # Without a new start(), later polls keep the previous result.
    dialog.activity_reported = False
    dialog.poll()
    assert dialog.outcome == 'completed'
