"""Typed lifecycle for the LiveStar mean-ppl-rise and top-k-ppl rise gates.

The numerical operations stay in :mod:`gate_core`.  This module owns only
the reference captured when a caption is born, the per-video running scale of
the gate statistic, and turning later score results into one fixed-shape
decision.  It deliberately has no model or IO dependency.
"""

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Set, Tuple

import numpy as np

from gate_core import gate_statistic, locate_top_k, scored_indices
from streaming_config import GateConfig


@dataclass(frozen=True)
class ScoreResult:
    ppl: float
    token_ids: Optional[Tuple[int, ...]] = None
    token_nll: Optional[Tuple[float, ...]] = None
    kv: Any = None


@dataclass(frozen=True)
class GateReference:
    t0: int
    #: ppl of the caption in its self_check request (last frame duplicated).
    #: The mean-ppl-rise gate multiplies it by alpha; the top-k gate compares
    #: token NLL against token_nll instead and never reads it.
    reference_ppl: float
    token_ids: Optional[Tuple[int, ...]]
    token_nll: Optional[Tuple[float, ...]]


@dataclass(frozen=True)
class GateDecision:
    fired: bool
    ppl: float
    statistic: Optional[float]
    token_ids: Optional[Tuple[int, ...]]
    #: the threshold the statistic was actually compared against. Equal to
    #: GateConfig.theta unless per-video standardisation is on and warmed up.
    theta_eff: Optional[float] = None
    #: this video's running mean / sd of the statistic BEFORE this frame was
    #: folded in, and how many frames that came from. Trace-only.
    stat_mean: Optional[float] = None
    stat_sd: Optional[float] = None
    stat_n: int = 0
    #: how much of theta_eff came from the video's own scale rather than the
    #: configured absolute theta; 0.0 whenever standardisation is off.
    scale_weight: float = 0.0
    #: top-k localisation on this frame, even when the gate stays silent:
    #: locate_i is the top-1 token, locate_j its word start, locate_n the
    #: caption's token count.
    locate_i: Optional[int] = None
    locate_j: Optional[int] = None
    locate_n: Optional[int] = None


class RunningScale:
    """Welford mean / sd of the gate statistic within ONE video.

    Cumulative rather than a decaying window on purpose: the defect it exists to
    remove is BETWEEN-video dispersion (measured: the gate's fires-per-second
    varies across videos with cv 0.64-1.24 where the GT's events-per-second
    varies with cv 0.41), not within-video drift. Every scored frame is folded
    in, firing frames included -- excluding them would make the estimate a
    function of the gate's own output and let a burst of fires drag the mean
    down and cause more firing.
    """

    __slots__ = ("n", "_mean", "_m2")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self._mean = 0.0
        self._m2 = 0.0

    @property
    def mean(self) -> float:
        return self._mean

    @property
    def sd(self) -> float:
        """Sample sd; 0.0 until two observations exist."""
        if self.n < 2:
            return 0.0
        return float(np.sqrt(self._m2 / (self.n - 1)))

    def update(self, value: float) -> None:
        value = float(value)
        self.n += 1
        delta = value - self._mean
        self._mean += delta / self.n
        self._m2 += delta * (value - self._mean)


class TokenIdentityError(RuntimeError):
    """The scored caption no longer has the reference token span length."""

    def __init__(self, expected: int, actual: int):
        self.expected = int(expected)
        self.actual = int(actual)
        super().__init__(
            "token identity broken: %d vs %d tokens" % (self.actual, self.expected)
        )


class StreamingGate:
    """Own the reference for one active caption and evaluate later scores."""

    def __init__(
        self,
        config: GateConfig,
        word_start_ids: Optional[Set[int]] = None,
        special_ids: Optional[Set[int]] = None,
    ):
        self.config = config
        self.word_start_ids = set(word_start_ids or ())
        self.special_ids = set(special_ids or ())
        self.reference: Optional[GateReference] = None
        self.scale = RunningScale()

    def reset_scale(self) -> None:
        """Start a new video. The running scale is per-video by definition."""
        self.scale.reset()

    def _theta_eff(self) -> Tuple[float, float]:
        """(threshold to use, weight the video's own scale carried).

        A hard warm-up cliff -- absolute theta for the first W frames, then
        standardised -- leaks exactly the defect this exists to remove: a video
        whose rises are simply larger fires on every one of those W frames. So
        the threshold is SHRUNK instead, blending continuously

            theta_eff = w * (mu_v + z * sd_v) + (1 - w) * prior,
            w = n / (n + prior_n)

        with `prior` the corpus standardised threshold `mu_0 + z * sd_0` when
        --gate-norm-prior-mean/-sd are given, and the absolute `theta` otherwise.
        The corpus form is the one to prefer: mu_0 and sd_0 are properties of the
        backbone and prompt, measured once off a --dump-rise trace, so `z` is the
        only number that moves with the operating point and `theta` drops out of
        the run. With the theta form, theta survives as the target for a video's
        first frames -- 4.4% of decisions but 9.6% of fires at prior_n = 0 --
        which is a second knob in all but name.
        """
        cfg = self.config
        if cfg.norm_z is None:
            return float(cfg.theta), 0.0
        if cfg.prior_is_corpus_scale:
            prior = float(cfg.norm_prior_mean) + cfg.norm_z * max(
                float(cfg.norm_prior_sd), float(cfg.norm_min_sigma))
        else:
            prior = float(cfg.theta)
        n = self.scale.n
        if n <= 0:
            return prior, 0.0
        sd = max(self.scale.sd, float(cfg.norm_min_sigma))
        standardised = self.scale.mean + cfg.norm_z * sd
        prior_n = float(cfg.norm_prior_n)
        w = 1.0 if prior_n <= 0 else n / (n + prior_n)
        return float(w * standardised + (1.0 - w) * prior), w

    def arm(self, t: int, score: ScoreResult) -> GateReference:
        token_ids = score.token_ids if self.config.k > 0 else None
        token_nll = score.token_nll if self.config.k > 0 else None
        if self.config.k > 0 and (token_ids is None or token_nll is None):
            raise ValueError("token-rise gate needs token ids and token NLL")
        reference = GateReference(
            t0=int(t),
            reference_ppl=float(score.ppl),
            token_ids=token_ids,
            token_nll=token_nll,
        )
        self.reference = reference
        return reference

    def decide(self, score: ScoreResult) -> GateDecision:
        reference = self.reference
        if reference is None:
            raise RuntimeError("streaming gate must be armed before decide()")

        if self.config.k <= 0:
            return GateDecision(
                fired=score.ppl > reference.reference_ppl * self.config.alpha,
                ppl=score.ppl,
                statistic=None,
                token_ids=None,
            )

        if score.token_ids is None or score.token_nll is None:
            raise ValueError("token-rise gate needs token ids and token NLL")
        if reference.token_nll is None:
            raise RuntimeError("token-rise gate reference has no token NLL")
        if len(score.token_nll) != len(reference.token_nll):
            raise TokenIdentityError(len(reference.token_nll), len(score.token_nll))

        rise = np.asarray(score.token_nll) - np.asarray(reference.token_nll)
        mask: Optional[Sequence[bool]] = None
        if self.config.exclude_special:
            mask = [token_id not in self.special_ids for token_id in score.token_ids]
        idx = scored_indices(rise, mask)
        statistic = gate_statistic(rise[idx], self.config.k) if idx.size else None
        # The threshold is read BEFORE this frame joins the running scale, so a
        # frame is never compared against a mean it helped set.
        mean_before, sd_before, n_before = (
            self.scale.mean, self.scale.sd, self.scale.n
        )
        theta_eff, scale_weight = self._theta_eff()
        located = locate_top_k(
            rise,
            score.token_ids,
            self.config.k,
            self.word_start_ids,
            treat_unknown_as_start=self.special_ids,
            score_mask=mask,
        )
        hit = None if located is None or not located[2] > theta_eff else located
        if statistic is not None:
            self.scale.update(statistic)
        return GateDecision(
            fired=hit is not None,
            ppl=score.ppl,
            statistic=statistic,
            token_ids=score.token_ids,
            theta_eff=theta_eff,
            stat_mean=(mean_before if n_before else None),
            stat_sd=(sd_before if n_before > 1 else None),
            stat_n=n_before,
            scale_weight=scale_weight,
            locate_i=(None if located is None else located[0]),
            locate_j=(None if located is None else located[1]),
            locate_n=(None if located is None else len(score.token_ids)),
        )


__all__ = [
    "GateDecision",
    "RunningScale",
    "GateReference",
    "ScoreResult",
    "StreamingGate",
    "TokenIdentityError",
]
