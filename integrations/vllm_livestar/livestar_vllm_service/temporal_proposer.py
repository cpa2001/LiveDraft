"""Request-scoped temporal drafts on vLLM's native GPU token-proposer path.

The target owns acceptance, penalties, EOS and KV rollback. Prefix mode only
offers the next old-caption tokens while the *entire* emitted prefix matches.
Lookup mode (``temporal_lookup``) instead finds the latest earlier
occurrence of the request's trailing n-gram in its own prompt + output, whose
assistant turns hold the previous captions, and pads every proposal to K.
No target logits or sampled tokens are copied to the CPU here.
"""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.spec_decode.ngram_proposer_gpu import NgramProposerGPU

MAX_DRAFT_TOKENS = 512
DRAFT_KEY = "livestar_temporal_draft"
LOOKUP_BLOCK = 1024  # start positions compared per backward scan step

QWEN3_5_FAMILY_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"}
)


def supports_temporal_model(hf) -> bool:
    """Whether a checkpoint can drive the token-only GPU proposer.

    Qwen3.5 resolves to several model types by variant (multimodal, text-only,
    dense MoE, text MoE); the proposer only reads request tokens, so all work.
    """
    return (
        hf.model_type in {"qwen3_vl", "qwen3_vl_moe"}
        or hf.model_type in QWEN3_5_FAMILY_TYPES
        or (
            hf.model_type == "internvl_chat"
            and hf.get_text_config().model_type == "internlm2"
        )
    )


@triton.jit
def _prepare_temporal_samples(
    sampled, history, lengths, discard, valid, counts, next_ids,
    SAMPLE_WIDTH: tl.constexpr, HISTORY_WIDTH: tl.constexpr,
    VOCAB: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.arange(0, BLOCK)
    token = tl.load(sampled + row * SAMPLE_WIDTH + pos,
                    mask=pos < SAMPLE_WIDTH, other=-1)
    keep = (pos < SAMPLE_WIDTH) & (token >= 0) & (token < VOCAB) & ~tl.load(discard + row)
    tl.store(valid + row * SAMPLE_WIDTH + pos, tl.where(keep, token, -1),
             mask=pos < SAMPLE_WIDTH)
    count = tl.sum(keep.to(tl.int32), 0)
    last = tl.max(tl.where(keep, pos, -1), 0)
    selected = tl.sum(tl.where(keep & (pos == last), token, 0), 0)
    end = tl.maximum(0, tl.load(lengths + row) - 1)
    backup = tl.load(history + row * HISTORY_WIDTH + end)
    tl.store(counts + row, count)
    tl.store(next_ids + row, tl.where(count > 0, selected, backup))


@triton.jit
def _temporal_propose(
    history,
    lengths,
    sampled,
    counts,
    drafts,
    prompt_lengths,
    draft_lengths,
    output,
    output_counts,
    HISTORY_WIDTH: tl.constexpr,
    SAMPLE_WIDTH: tl.constexpr,
    DRAFT_WIDTH: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    previous_end = tl.load(lengths + row)
    count = tl.load(counts + row)
    prompt_len = tl.load(prompt_lengths + row)
    draft_len = tl.load(draft_lengths + row)
    emitted = previous_end + count - prompt_len
    pos = tl.arange(0, BLOCK)

    # Preserve emitted tokens for the next decode step's prefix check.
    new_token = tl.load(
        sampled + row * SAMPLE_WIDTH + pos, mask=pos < SAMPLE_WIDTH, other=-1
    )
    write_pos = previous_end + pos
    tl.store(
        history + row * HISTORY_WIDTH + write_pos,
        new_token,
        mask=(pos < count) & (write_pos < HISTORY_WIDTH) & (new_token >= 0),
    )

    absolute = prompt_len + pos
    compare = (pos < draft_len) & (pos < emitted)
    prior_token = tl.load(
        history + row * HISTORY_WIDTH + absolute,
        mask=compare & (absolute < previous_end),
        other=-1,
    )
    current_offset = absolute - previous_end
    current_token = tl.load(
        sampled + row * SAMPLE_WIDTH + current_offset,
        mask=compare & (current_offset >= 0) & (current_offset < count),
        other=-1,
    )
    actual = tl.where(absolute < previous_end, prior_token, current_token)
    expected = tl.load(drafts + row * DRAFT_WIDTH + pos, mask=pos < draft_len, other=-1)
    mismatch = tl.sum((compare & (actual != expected)).to(tl.int32), 0) > 0
    eligible = (count > 0) & (emitted > 0) & (emitted < draft_len) & ~mismatch
    available = tl.minimum(draft_len - emitted, HISTORY_WIDTH - previous_end - count)
    n = tl.where(eligible, tl.maximum(0, tl.minimum(K, available)), 0)
    candidate = tl.load(
        drafts + row * DRAFT_WIDTH + emitted + pos, mask=eligible & (pos < n), other=-1
    )
    tl.store(output + row * K + pos, candidate, mask=pos < K)
    tl.store(output_counts + row, n)


@triton.jit
def _temporal_lookup(
    history,
    lengths,
    sampled,
    counts,
    output,
    output_counts,
    HISTORY_WIDTH: tl.constexpr,
    SAMPLE_WIDTH: tl.constexpr,
    SAMPLE_BLOCK: tl.constexpr,
    K: tl.constexpr,
    K_BLOCK: tl.constexpr,
    MIN_N: tl.constexpr,
    MAX_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = history + row * HISTORY_WIDTH
    previous_end = tl.load(lengths + row)
    count = tl.load(counts + row)

    # Append this step's emitted tokens to the request's token history.
    spos = tl.arange(0, SAMPLE_BLOCK)
    new_token = tl.load(sampled + row * SAMPLE_WIDTH + spos, mask=spos < SAMPLE_WIDTH, other=-1)
    write_pos = previous_end + spos
    tl.store(base + write_pos, new_token,
             mask=(spos < count) & (write_pos < HISTORY_WIDTH) & (new_token >= 0))
    tl.debug_barrier()
    end = tl.minimum(previous_end + count, HISTORY_WIDTH)

    # Longest n first; for each n the latest start s with s + n <= end - 1,
    # scanning blocks backwards from the end and stopping at the first hit.
    pos = tl.arange(0, BLOCK)
    best = previous_end * 0 - 1  # loop-carried int32 scalars
    best_n = previous_end * 0
    for i in tl.static_range(MAX_N - MIN_N + 1):
        n = MAX_N - i
        hi = tl.where(count > 0, end - n - 1, -1)
        while (hi >= 0) & (best < 0):
            start = hi - pos
            match = start >= 0
            for j in tl.static_range(MAX_N):  # positions j >= n do not count
                want = tl.load(base + end - n + j, mask=j < n, other=-1)
                got = tl.load(base + start + j, mask=(start >= 0) & (j < n), other=-1)
                match = match & ((got == want) | (j >= n))
            hit = tl.max(tl.where(match, start, -1), 0)
            best_n = tl.where(hit >= 0, n, best_n)
            best = hit
            hi -= BLOCK

    kpos = tl.arange(0, K_BLOCK)
    first = best + best_n
    n_valid = tl.where(best >= 0, tl.minimum(K, end - first), 0)
    pad = tl.load(base + tl.maximum(end - 1, 0))
    proposal = tl.load(base + first + kpos, mask=kpos < n_valid, other=0)
    tl.store(output + row * K + kpos, tl.where(kpos < n_valid, proposal, pad), mask=kpos < K)
    tl.store(output_counts + row, n_valid)


def lookup_reference(tokens, k, min_n, max_n):
    """CPU reference for the lookup kernel: valid proposal before padding."""
    end = len(tokens)
    for n in range(max_n, min_n - 1, -1):
        if end - n - 1 < 0:
            continue
        suffix = list(tokens[end - n:])
        for start in range(end - n - 1, -1, -1):
            if list(tokens[start:start + n]) == suffix:
                return list(tokens[start + n:start + n + k])
    return []


def propose_reference(draft, emitted, k):
    """CPU reference for prefix/cutoff tests; never used in the serving path."""
    if (
        not emitted
        or len(emitted) >= len(draft)
        or list(emitted) != list(draft[: len(emitted)])
    ):
        return []
    return list(draft[len(emitted) : len(emitted) + k])


class TemporalProposerGPU(NgramProposerGPU):
    """Reuse native GPU input bookkeeping with a bounded caption lookup kernel."""

    def __init__(self, vllm_config, device, runner):
        spec = vllm_config.speculative_config
        self.k = spec.num_speculative_tokens
        if not 1 <= self.k <= 128:
            raise ValueError("temporal block size must be in 1..128")
        # Lookup mode: n-gram range in the request's own tokens (None = prefix).
        self.lookup = (
            (spec.prompt_lookup_min, spec.prompt_lookup_max)
            if getattr(spec, "temporal_lookup", False)
            else None
        )
        self.device = device
        self.runner = runner
        hf = vllm_config.model_config.hf_config
        if not supports_temporal_model(hf):
            raise ValueError(
                "temporal_gpu supports Qwen3-VL, Qwen3.5 and InternVL3/InternLM2; "
                f"got {hf.model_type}"
            )
        parallel = vllm_config.parallel_config
        if any(
            getattr(parallel, name) != 1
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
            )
        ):
            raise ValueError("temporal_gpu currently requires a single GPU")
        n = vllm_config.scheduler_config.max_num_seqs
        if n != 1:
            raise ValueError("temporal_gpu currently requires max_num_seqs=1")
        self._rows = None
        self._request_states = ()
        self._copy_done = torch.cuda.Event()
        self._draft_cpu = torch.full(
            (n, MAX_DRAFT_TOKENS), -1, dtype=torch.int32, pin_memory=True
        )
        self._prompt_cpu = torch.zeros(n, dtype=torch.int32, pin_memory=True)
        self._length_cpu = torch.zeros(n, dtype=torch.int32, pin_memory=True)
        self._draft = torch.empty_like(self._draft_cpu, device=device)
        self._prompt = torch.empty_like(self._prompt_cpu, device=device)
        self._length = torch.empty_like(self._length_cpu, device=device)

    def _refresh_drafts(self):
        batch = self.runner.input_batch
        # Request IDs can be reused after completion; include the state identity.
        rows = tuple((r, id(self.runner.requests[r])) for r in batch.req_ids)
        if rows == self._rows:
            return
        if self._rows is not None:
            self._copy_done.synchronize()
        for i, (req_id, _) in enumerate(rows):
            request = self.runner.requests[req_id]
            params = request.sampling_params
            draft = (params.extra_args or {}).get(DRAFT_KEY, ()) if params else ()
            if len(draft) > MAX_DRAFT_TOKENS or any(
                type(t) is not int or not 0 <= t < batch.vocab_size for t in draft
            ):
                raise ValueError("invalid temporal draft")
            if draft and (
                params.temperature != 0 or params.prompt_logprobs is not None
            ):
                raise ValueError("temporal drafts require greedy generation")
            self._draft_cpu[i].fill_(-1)
            if draft:
                self._draft_cpu[i, : len(draft)] = torch.tensor(
                    draft, dtype=torch.int32
                )
            self._prompt_cpu[i] = len(request.prompt_token_ids)
            self._length_cpu[i] = len(draft)
        n = len(rows)
        self._draft[:n].copy_(self._draft_cpu[:n], non_blocking=True)
        self._prompt[:n].copy_(self._prompt_cpu[:n], non_blocking=True)
        self._length[:n].copy_(self._length_cpu[:n], non_blocking=True)
        self._copy_done.record()
        self._rows = rows
        # Keep old identities alive so a recycled request ID cannot also reuse
        # a freed object's address and accidentally retain its draft table.
        self._request_states = tuple(self.runner.requests[r] for r in batch.req_ids)

    def update_token_ids_ngram(self, sampled_token_ids, gpu_input_batch,
                              token_ids_gpu, num_tokens_no_spec, discard_request_mask):
        """Fuse native padded-token masking/counting, avoiding many tiny ops."""
        n = gpu_input_batch.num_reqs
        valid = torch.empty_like(sampled_token_ids)
        counts = torch.empty(n, dtype=torch.int32, device=self.device)
        next_ids = torch.empty(n, dtype=sampled_token_ids.dtype, device=self.device)
        width = sampled_token_ids.shape[1]
        _prepare_temporal_samples[(n,)](
            sampled_token_ids, token_ids_gpu, num_tokens_no_spec,
            discard_request_mask, valid, counts, next_ids,
            SAMPLE_WIDTH=width, HISTORY_WIDTH=token_ids_gpu.shape[1],
            VOCAB=gpu_input_batch.vocab_size, BLOCK=triton.next_power_of_2(width),
        )
        return next_ids, counts, valid

    def add_short_decode_graphs(self, dispatcher, *, all_attention_supports_full):
        """Keep ordinary single-request decode on an exact one-token FULL graph.

        MRV1 rounds every capture size up to a multiple of K+1, so with one
        sequence even a no-draft decode step is padded from 1 to K+1 tokens and
        replayed as a PIECEWISE graph (plain serving uses a 1-token FULL graph).
        Restore only the exact one-token shape. Partial verification blocks keep
        native PIECEWISE execution and full blocks the native uniform K+1 graph.
        The v4 attempt at this shape exposed Qwen3-VL's DeepStack buffer leak;
        it is safe only with the captured unconditional clear in the native patch.
        """
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor

        config = dispatcher.vllm_config
        if (not all_attention_supports_full or config.lora_config is not None
                or config.scheduler_config.max_num_seqs != 1
                or dispatcher.cudagraph_mode != CUDAGraphMode.FULL_AND_PIECEWISE):
            return
        compile_config = config.compilation_config
        compile_config.cudagraph_capture_sizes = sorted(set(
            compile_config.cudagraph_capture_sizes) | {1})
        dispatcher.initialize_cudagraph_keys(dispatcher.cudagraph_mode, self.k + 1)
        # Capture uses the same dispatcher as execution and FULL wins over a
        # PIECEWISE key of the same shape; drop the one-token PIECEWISE key so
        # native PIECEWISE capture does not dispatch to FULL.
        dispatcher.cudagraph_keys[CUDAGraphMode.PIECEWISE] = {
            key for key in dispatcher.cudagraph_keys[CUDAGraphMode.PIECEWISE]
            if key.num_tokens != 1
        }
        dispatcher.add_cudagraph_key(CUDAGraphMode.FULL, BatchDescriptor(
            num_tokens=1, num_reqs=1, uniform=False,
            has_lora=False, num_active_loras=0))

    def propose(
        self,
        num_speculative_tokens,
        num_tokens_no_spec,
        token_ids_gpu,
        valid_sampled_token_ids_gpu,
        valid_sampled_tokens_count,
    ):
        if num_speculative_tokens != self.k:
            raise ValueError("dynamic temporal block sizing is not supported")
        n = num_tokens_no_spec.shape[0]
        output = torch.empty((n, self.k), dtype=torch.int32, device=self.device)
        counts = torch.empty(n, dtype=torch.int32, device=self.device)
        if self.lookup is not None:
            # Client drafts are ignored: the prompt already holds the captions.
            width = valid_sampled_token_ids_gpu.shape[1]
            _temporal_lookup[(n,)](
                token_ids_gpu,
                num_tokens_no_spec,
                valid_sampled_token_ids_gpu,
                valid_sampled_tokens_count,
                output,
                counts,
                HISTORY_WIDTH=token_ids_gpu.shape[1],
                SAMPLE_WIDTH=width,
                SAMPLE_BLOCK=triton.next_power_of_2(width),
                K=self.k,
                K_BLOCK=triton.next_power_of_2(self.k),
                MIN_N=self.lookup[0],
                MAX_N=self.lookup[1],
                BLOCK=LOOKUP_BLOCK,
            )
            return output, counts
        self._refresh_drafts()
        _temporal_propose[(n,)](
            token_ids_gpu,
            num_tokens_no_spec,
            valid_sampled_token_ids_gpu,
            valid_sampled_tokens_count,
            self._draft,
            self._prompt,
            self._length,
            output,
            counts,
            HISTORY_WIDTH=token_ids_gpu.shape[1],
            SAMPLE_WIDTH=valid_sampled_token_ids_gpu.shape[1],
            DRAFT_WIDTH=MAX_DRAFT_TOKENS,
            K=self.k,
            BLOCK=MAX_DRAFT_TOKENS,
        )
        return output, counts

    def load_model(self, *args, **kwargs):
        pass
