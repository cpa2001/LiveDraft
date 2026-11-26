"""Contracts for online transcript: a commit adds a line, a revise replaces the last one."""

import os
import sys

import pytest


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "inference"))

import online_transcript as D  # noqa: E402


def _e(t, text, kind):
    return D.FireEvent(t=t, text=text, kind=kind)


def test_commits_append_lines():
    utterances = D.fold([_e(0, "A", D.BIRTH), _e(3, "B", D.COMMIT), _e(7, "C", D.COMMIT)])
    assert [u.text for u in utterances] == ["A", "B", "C"]
    assert [u.t_start for u in utterances] == [0, 3, 7]
    assert all(u.n_revisions == 0 for u in utterances)


def test_revise_replaces_the_last_line_and_keeps_its_start():
    utterances = D.fold([_e(0, "A", D.BIRTH), _e(3, "A2", D.REVISE), _e(5, "A3", D.REVISE),
                         _e(8, "B", D.COMMIT)])
    assert [(u.t_start, u.t_final, u.text, u.n_revisions) for u in utterances] == [
        (0, 5, "A3", 2), (8, 8, "B", 0)]


def test_revise_can_replace_the_birth():
    utterances = D.fold([_e(0, "A", D.BIRTH), _e(2, "A2", D.REVISE)])
    assert [(u.t_start, u.t_final, u.text) for u in utterances] == [(0, 2, "A2")]


def test_stream_must_open_with_one_birth():
    with pytest.raises(ValueError, match="open with a birth"):
        D.fold([_e(0, "A", D.COMMIT)])
    with pytest.raises(ValueError, match="birth after"):
        D.fold([_e(0, "A", D.BIRTH), _e(3, "B", D.BIRTH)])


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown fire kind"):
        D.fold([_e(0, "A", D.BIRTH), _e(3, "B", "scored")])


def test_to_result_reads_start_or_final():
    utterances = D.fold([_e(0, "A", D.BIRTH), _e(3, "A2", D.REVISE)])
    assert D.to_result(utterances, "start") == [(0, "A2")]
    assert D.to_result(utterances, "final") == [(3, "A2")]
    with pytest.raises(ValueError):
        D.to_result(utterances, "middle")


def test_as_dicts():
    utterances = D.fold([_e(0, "A", D.BIRTH), _e(3, "A2", D.REVISE)])
    assert D.as_dicts(utterances) == [
        {"t_start": 0, "t_final": 3, "text": "A2", "n_revisions": 1}]
