"""Focused owner-boundary tests for the typed streaming gate."""

import math
import os
import sys

import pytest


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "inference"))

from streaming_config import GateConfig  # noqa: E402
from streaming_gate import (GateDecision, ScoreResult, StreamingGate)  # noqa: E402


def test_scalar_decision_keeps_the_strict_greater_than_boundary():
    config = GateConfig(alpha=1.05, k=0, theta=math.log(1.05),
                        exclude_special=False, num_runs=1,
                        recall_in_context=False)
    gate = StreamingGate(config)
    gate.arm(3, ScoreResult(2.0))

    assert gate.decide(ScoreResult(2.1)).fired is False
    assert gate.decide(ScoreResult(2.1000001)).fired is True



def _cfg(**kw):
    base = dict(alpha=1.05, k=1, theta=2.0, exclude_special=False, num_runs=1,
                recall_in_context=False)
    base.update(kw)
    return GateConfig(**base)


def _rise_score(values):
    """A ScoreResult whose rise against an all-zero reference is `values`."""
    n = len(values)
    return ScoreResult(1.0, token_ids=tuple(range(1, n + 1)),
                       token_nll=tuple(float(v) for v in values))


def _armed(config):
    gate = StreamingGate(config, word_start_ids=set(range(1, 64)))
    gate.arm(0, _rise_score([0.0, 0.0, 0.0]))
    return gate


def test_normalisation_defaults_off_and_leaves_theta_absolute():
    config = _cfg()
    assert config.norm_z is None and config.normalised is False
    gate = _armed(config)
    for value in (0.0, 1.0, 5.0, 0.5, 9.0):
        decision = gate.decide(_rise_score([value, value, value]))
        assert decision.theta_eff == config.theta
        assert decision.scale_weight == 0.0
        assert decision.fired is (value > config.theta)


def test_locate_is_filled_on_silent_frames():
    gate = _armed(_cfg(theta=2.0))
    decision = gate.decide(_rise_score([0.2, 0.8, 0.3]))
    assert decision.fired is False
    assert (decision.locate_i, decision.locate_j, decision.locate_n) == (1, 1, 3)


def test_locate_on_trigger():
    gate = _armed(_cfg(theta=0.5))
    decision = gate.decide(_rise_score([0.2, 0.8, 0.3]))
    assert decision.fired is True
    assert decision.locate_j == 1
    assert decision.locate_i == 1
    assert decision.locate_n == 3


def test_the_first_scored_frame_still_sees_the_absolute_theta():
    """n = 0 means the video has contributed nothing yet, so the shrunk
    threshold must be exactly the configured one -- otherwise turning
    normalisation on would change a decision it has no evidence for."""
    gate = _armed(_cfg(norm_z=-99.0, norm_prior_n=0.0))
    assert gate.decide(_rise_score([1.0] * 3)).theta_eff == 2.0


def test_threshold_shrinks_from_absolute_towards_the_video_scale():
    config = _cfg(norm_z=1.0, norm_prior_n=3.0)
    gate = _armed(config)
    weights, seen = [], []
    for value in (1.0, 3.0, 2.0, 4.0, 2.0):
        decision = gate.decide(_rise_score([value] * 3))
        n = len(seen)
        if n:
            mean = sum(seen) / n
            sd = (sum((v - mean) ** 2 for v in seen) / (n - 1)) ** 0.5 if n > 1 else 0.0
            w = n / (n + 3.0)
            assert decision.theta_eff == pytest.approx(w * (mean + sd) + (1 - w) * config.theta)
            assert decision.scale_weight == pytest.approx(w)
            weights.append(w)
        seen.append(value)
    assert weights == sorted(weights)          # monotone, no cliff


def test_prior_n_zero_uses_the_video_scale_from_its_second_frame():
    config = _cfg(norm_z=0.0, norm_prior_n=0.0)
    gate = _armed(config)
    gate.decide(_rise_score([1.0] * 3))
    gate.decide(_rise_score([3.0] * 3))        # scale is now mean 2.0 over n=2
    decision = gate.decide(_rise_score([2.5] * 3))
    assert decision.scale_weight == 1.0
    assert decision.stat_n == 2
    assert decision.theta_eff == pytest.approx(2.0)
    assert decision.fired is True              # judged on the PRIOR mean, 2.5 > 2.0


def test_a_frame_is_never_compared_against_a_mean_it_helped_set():
    gate = _armed(_cfg(norm_z=0.0, norm_prior_n=0.0))
    gate.decide(_rise_score([1.0] * 3))
    gate.decide(_rise_score([3.0] * 3))
    decision = gate.decide(_rise_score([2.5] * 3))
    assert decision.stat_mean == pytest.approx(2.0)   # not 2.166..., which would
    assert decision.stat_n == 2                       # include this frame


def test_min_sigma_floors_a_degenerate_video():
    """A video whose statistic never moves would otherwise get a threshold at
    its own mean and fire on any frame a hair above it."""
    def run(min_sigma):
        gate = _armed(_cfg(norm_z=2.0, norm_prior_n=0.0, norm_min_sigma=min_sigma))
        for _ in range(4):
            gate.decide(_rise_score([1.0] * 3))
        return gate.decide(_rise_score([1.0001] * 3))

    assert run(0.0).fired is True
    floored = run(0.5)
    assert floored.theta_eff == pytest.approx(1.0 + 2.0 * 0.5)
    assert floored.fired is False


def test_scale_is_per_video_and_resettable():
    config = _cfg(norm_z=1.0, norm_prior_n=1.0)
    gate = _armed(config)
    for _ in range(4):
        gate.decide(_rise_score([7.0] * 3))
    assert gate.scale.n == 4 and gate.scale.mean == pytest.approx(7.0)
    gate.reset_scale()
    assert gate.scale.n == 0
    assert gate.decide(_rise_score([3.0] * 3)).theta_eff == config.theta


def test_normalisation_never_touches_the_mean_ppl_rise_gate():
    config = _cfg(k=0, norm_z=0.0, norm_prior_n=0.0)
    gate = StreamingGate(config)
    gate.arm(3, ScoreResult(2.0))
    assert gate.decide(ScoreResult(2.1)).fired is False
    assert gate.decide(ScoreResult(2.1000001)).fired is True
    assert gate.scale.n == 0


def test_standardisation_equalises_two_videos_of_different_scale():
    """The defect this exists for: the same absolute theta fires far more often
    on a video whose rises are simply larger, whatever it is showing. Once the
    video's own scale carries the threshold, the two fire identically -- from
    the SECOND scored frame on; see the first-frame test below."""
    calm = [1.0, 1.2, 0.8, 1.1, 0.9, 1.3, 0.7, 2.4, 1.0, 1.1]
    loud = [10.0 * v for v in calm]

    def fires(values, config):
        gate = _armed(config)
        return [gate.decide(_rise_score([v] * 3)).fired for v in values]

    absolute = _cfg(theta=2.0)
    assert sum(fires(calm, absolute)) == 1
    assert sum(fires(loud, absolute)) == 10        # every frame, on scale alone

    standardised = _cfg(norm_z=1.5, norm_prior_n=0.0)
    assert fires(calm, standardised)[1:] == fires(loud, standardised)[1:]


def test_the_first_scored_frame_is_the_one_place_the_scale_cannot_help():
    """A video's first scored frame carries no evidence about that video's own
    scale, so it is judged on the absolute theta and the loud video fires there
    where the calm one does not. Irreducible, and the whole residual: one frame
    of roughly twenty-two. Suppressing it instead would silence the gate on the
    frame right after the opening caption, which is where a real cut often is."""
    calm, loud = 1.0, 10.0
    config = _cfg(norm_z=1.5, norm_prior_n=0.0)

    first_calm = _armed(config).decide(_rise_score([calm] * 3))
    first_loud = _armed(config).decide(_rise_score([loud] * 3))
    assert first_calm.theta_eff == first_loud.theta_eff == config.theta
    assert first_calm.scale_weight == first_loud.scale_weight == 0.0
    assert (first_calm.fired, first_loud.fired) == (False, True)


def test_a_stronger_prior_leaves_more_of_the_scale_defect_in_place():
    calm = [1.0, 1.2, 0.8, 1.1, 0.9, 1.3, 0.7, 2.4, 1.0, 1.1]
    loud = [10.0 * v for v in calm]

    def fires(values, prior_n):
        gate = _armed(_cfg(norm_z=1.5, norm_prior_n=prior_n))
        return sum(gate.decide(_rise_score([v] * 3)).fired for v in values)

    gap = [fires(loud, p) - fires(calm, p) for p in (0.0, 2.0, 5.0)]
    assert gap == sorted(gap)
    assert gap[0] == 1          # the first frame only; see the test above
    assert gap[-1] > gap[0]


def test_corpus_prior_replaces_theta_entirely():
    """The knob-count fix: with a corpus mean/sd given, theta never enters the
    threshold at any n, so z is the only number that moves with the operating
    point. Changing theta must then change nothing."""
    common = dict(norm_z=1.5, norm_prior_n=3.0, norm_prior_mean=11.9, norm_prior_sd=4.65)
    a = _armed(_cfg(theta=2.0, **common))
    b = _armed(_cfg(theta=999.0, **common))
    values = [3.0, 5.0, 2.0, 8.0, 4.0, 1.0]
    fired_a = [a.decide(_rise_score([v] * 3)).fired for v in values]
    fired_b = [b.decide(_rise_score([v] * 3)).fired for v in values]
    assert fired_a == fired_b

    first = _armed(_cfg(theta=2.0, **common)).decide(_rise_score([1.0] * 3))
    assert first.theta_eff == pytest.approx(11.9 + 1.5 * 4.65)   # corpus, not theta


def test_theta_still_governs_when_no_corpus_prior_is_given():
    """The inverse, so the two regimes cannot be confused: without the corpus
    numbers the first frame is judged on theta and z cannot reach it."""
    cfg = _cfg(norm_z=1.5, norm_prior_n=0.0)
    assert cfg.prior_is_corpus_scale is False
    assert _armed(cfg).decide(_rise_score([1.0] * 3)).theta_eff == cfg.theta


def test_a_half_specified_corpus_prior_is_ignored_not_half_applied():
    for half in (dict(norm_prior_mean=11.9), dict(norm_prior_sd=4.65)):
        cfg = _cfg(norm_z=1.5, norm_prior_n=0.0, **half)
        assert cfg.prior_is_corpus_scale is False
        assert _armed(cfg).decide(_rise_score([1.0] * 3)).theta_eff == cfg.theta
