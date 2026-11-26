from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from . import SCHEMA_VERSION


class SamplingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = 0.0
    max_tokens: int = 16
    prompt_logprobs: int | None = None
    prompt_logprobs_start: StrictInt | None = None
    prompt_logprobs_end: StrictInt | None = None
    skip_reading_prefix_cache: bool
    repetition_penalty: float = 1.0
    stop_token_ids: list[int] = Field(default_factory=list)
    bad_words: list[str] = Field(default_factory=list)
    skip_special_tokens: bool = True
    top_p: float = 1.0
    top_k: int = -1
    presence_penalty: float = 0.0
    seed: int | None = None
    # Log probabilities of each generated token: None for none, 0 for the chosen token only.
    logprobs: int | None = None


class ImagePart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uuid: str
    path: str | None = None
    data_url: str | None = None


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    request_id: str
    token_ids: list[int] = Field(min_length=1)
    images: list[ImagePart] = Field(default_factory=list)
    sampling: SamplingSpec
    model: str | None = None
    temporal_draft_ids: list[StrictInt] | None = Field(default=None, min_length=1, max_length=512)


class BeamSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    request_id: str
    token_ids: list[int] = Field(min_length=1)
    images: list[ImagePart] = Field(default_factory=list)
    beam_width: int
    max_tokens: int
    temperature: float = 0.0
    length_penalty: float = 1.0
    ignore_eos: bool = False
    include_stop_str_in_output: bool = True
    # Non-neutral repetition penalty needs sign-dependent logits processing;
    # this endpoint currently supports the neutral value only.
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=1.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    model: str | None = None


class GatedGenerateRequest(BaseModel):
    """Score a fixed response, then generate from the unlabelled same prompt."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    generation: GenerateRequest
    reference_token_ids: list[StrictInt] = Field(min_length=1)
    reference_nll: list[float] = Field(min_length=1)
    scored_indices: list[StrictInt] = Field(min_length=1)
    theta: float

    @model_validator(mode="after")
    def validate_reference(self):
        n = len(self.reference_token_ids)
        if len(self.reference_nll) != n or any(t < 0 for t in self.reference_token_ids):
            raise ValueError("reference token/NLL identity is invalid")
        if self.scored_indices != sorted(set(self.scored_indices)) or any(
            i < 0 or i >= n for i in self.scored_indices
        ):
            raise ValueError("scored_indices must be distinct ordered reference positions")
        s = self.generation.sampling
        if s.prompt_logprobs is not None or s.prompt_logprobs_start is not None or s.prompt_logprobs_end is not None:
            raise ValueError("generation branch must not request prompt scores")
        if s.temperature != 0 or self.generation.temporal_draft_ids is not None:
            raise ValueError("gated generation requires greedy decoding without explicit prefix drafts")
        return self


class CacheClearRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    request_id: str
    reason: str
    multimodal: bool = False


def require_schema(version: int) -> None:
    if version != SCHEMA_VERSION:
        raise ValueError("unsupported livestar schema_version %s" % version)
