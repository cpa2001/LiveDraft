# Streaming Inference on vLLM: Mechanisms

The vLLM pipeline combines causal frame arrival, a top-$k$ NLL-rise verification
gate, self-speculative temporal drafting, and agreement-gated revision (online
via `public-clip` by default, or offline via `derive_revise`). The sections
below detail request construction, verification, decoding, and revision.

[Run commands](STREAMING_CLIENT.md) | [Method overview](METHOD.md)

## 0. Overview

**Setting.**
- Frames of one video arrive causally (e.g., at 1 FPS).
- At every frame, the system verifies the current live draft against the new frame in one parallel pass.
- When verification refutes the draft, it regenerates a new sentence conditioned on recent frames and retained output history.
- By default (`--history-session public-clip`), **agreement-gated revision** updates the live draft in place in both the delivered output and the model history whenever normalized prefix overlap $\rho(y, y') \ge \gamma$ (default $\gamma = 0.1$); otherwise the previous draft is committed and a new entry opens. An optional offline fold (§6) applies the same rule purely as post-processing when `--history-session inference` is selected.

The default LiveDraft configuration consists of:
- the top-1 NLL-rise gate (§3);
- a greedy caption request (§4), served by patched `vllm serve` with GPU history-lookup speculative decoding (§5.3, $h \in \{4,3,2,1\}$, $K = 4$);
- online agreement-gated revision (`public-clip`, see [METHOD.md §5](METHOD.md#5-online-revision-modes-and-ablation-flags)).

| component | role | section |
|---|---|---|
| Causal frame manifest, virtual/paced service clock | Reproducible arrivals | §2 |
| Short-term memory (STM) | Bounds the visual/text context | §1.2 |
| Self-check arming after each draft | Records reference surprisals $s^0$ | §3.1 |
| **Top-$k$ NLL-rise gate ($k = 1$)** | Verify live draft (**Hold** vs. regenerate) | §3 |
| Concise SVO caption instruction | Caption format for Qwen3-VL, InternVL3, Qwen3.5 | §4 |
| **Temporal speculative decoding, lookup mode** | Verified $n$-gram reuse of request history | §5.3–5.4 |
| Temporal speculative decoding, prefix mode | Explicit prior-draft prefix reuse | §5.2 |
| **Agreement-gated revision** | Online `public-clip` revision (default) or offline fold | §6 |
| ToMe merge (256 → 16 tokens per frame) inside vLLM | Serves LiveStar-8B on vLLM | §2.3 |

LiveStarPro's long-term memory is **off** on vLLM: the RecursiveEventTree, retrieval and the HF KV cache. Evicted clips are dropped (`inference/streaming_vllm.py`), and vLLM prefix caching takes the KV cache's place.

## 1. Pipeline

### 1.1 Per-frame loop

> **Note:** The flowchart and Algorithm 1 below show the base append-only loop
> (`--history-session inference`, with optional offline Revise fold). In the
> default online `public-clip` mode, lines 9–12 instead perform agreement-gated
> in-place revision in both $\mathcal{Y}_t$ and $\mathcal{H}_t$ (see §6 and
> [METHOD.md](METHOD.md)).

```mermaid
flowchart TD
    A["Frame t arrives<br/>causal manifest, 1 FPS"] --> B{"t = 0 ?"}
    B -- "yes" --> G
    B -- "no" --> C["Gate score request<br/>per-token NLL of the active caption c<br/>given the context up to frame t"]
    C --> D{"top-k NLL rise over c > θ ?"}
    D -- "no: silent" --> E["Frame t joins the active clip"]
    D -- "yes: fire" --> F["Close the active clip with caption c"]
    F --> G["Caption request<br/>greedy; drafts verified on the server"]
    G --> H["Open a new clip at frame t<br/>the new caption becomes active"]
    H --> I["Re-arm: self-check score<br/>stores the reference NLL per token"]
    I --> J["Deliver the fire: time t, caption"]
    E --> K["STM compress<br/>Peak-End pruning, then oldest-clip eviction"]
    J --> K
    K --> A
    J -.-> L["Offline, optional:<br/>Revise fold"]
```

```text
Algorithm 1  Streaming loop, one video (client)
input: frames f_0, f_1, ... ; gate width k (B: k = 1) ; threshold θ in nats
 1  clear the service's prefix cache                         # video boundary
 2  c ← Generate(ctx(0)) ; open clip {0} with caption c
 3  ref ← ScoreTokens(c | ctx(0), frame 0 repeated)          # self-check arming
 4  deliver (0, c)
 5  for t = 1, 2, ...
 6      ℓ ← ScoreTokens(c | ctx(t))                          # prompt logprobs, no decoding
 7      r_i ← ℓ_i − ref_i  for every scored position i
 8      if mean of the k largest r_i over non-special positions > θ
 9          close the active clip with caption c
10          c ← Generate(ctx(t)) ; open clip {t} with caption c
11          ref ← ScoreTokens(c | ctx(t), frame t repeated)
12          deliver (t, c)
13      else
14          add frame t to the active clip
15      STM.compress()
```

Each frame score is used only by Peak-End pruning:
- a silent frame's score is its gate perplexity;
- a clip's birth frame's score is its self-check perplexity.

Code: `_init_frame` and `_step_frame` (`inference/streaming_infer.py`), and `step_arrival` (`inference/streaming_infer.py`).

### 1.2 Request context

Every request is built from the STM by one function pair, `_derive_history` and `_frame_question` (`inference/streaming_infer.py`):

- **History.** One (user, assistant) turn per STM clip, oldest first.
  - The user turn holds the clip's frame markers.
  - The assistant turn holds the clip's caption.
  - The task instruction leads the oldest turn still in memory, so it moves forward as clips are evicted.
  - In the gate request, the active clip, including its silent frames, is the last history turn, with the active caption as its answer.
- **Question.** The marker of the current frame only: `Frame at 12.000000 s (image PTS 11.967000 s): <image>` (`inference/streaming_infer.py`).
- **Answer.**
  - Score requests teacher-force a known caption and read its prompt logprobs.
  - Generate requests decode a new caption.

The gate request at frame t and the caption request at the same frame share their prompt up to the final assistant turn, so the second one is served largely from the prefix cache. The gate never sees a different context from the one it is deciding for.

**STM** (`inference/tshm.py`):
- The budget `l_max` counts frame tokens plus the tokens of closed clips' captions. It is ten frames' worth: 2520 = 10 × 252 on Qwen3-VL, 160 = 10 × 16 on LiveStar-8B (`inference/streaming_config.py`).
- Over budget, clips are pruned oldest-first. Each clip keeps only the frames whose score is at or below the clip's median.
- If that is not enough, whole oldest clips are evicted. The active clip is never evicted.
- Frames that leave the STM leave every later request.

### 1.3 Requests per frame



| frame | requests |
|---|---|
| t = 0 | generate, self-check score |
| silent frame | 1 gate score (prefill only, `prompt_logprobs=0`, `max_tokens=1`) |
| fired frame | gate score, generate, self-check score |

A silent frame costs one prefill. Generation runs only at fires, which is where speculative decoding (§5) acts.

## 2. Runtime: causal arrival and serving

### 2.1 Frame evidence and the clock

**Frame manifest.** Frames are decoded once and frozen in a manifest (`evaluate/vllm_eval/prepare_qwen3vl_arrivals.py`).
- Target time i is `source_start + i / fps`.
- Its evidence frame is the latest source frame whose PTS is at or before that time, never rounded up. A duplicate frame is refused (`inference/streaming_arrival.py`).
- Both times appear in the prompt marker. Each image is identified by its sha256.

**Clock.** The executor runs on a virtual service clock (`inference/streaming_arrival.py`).
- Each frame's foreground work is measured in wall time: image load, all HTTP requests for that frame, and the Python work in between.
- When the executor is idle before the next release, the virtual time jumps to that release instead of sleeping.
- Frames are released in order and never dropped. A slow executor builds a backlog.

**FPS** = Σ frames / Σ executor service seconds (`evaluate/vllm_eval/eval_qwen3vl_vllm.py`). It excludes idle time, warm-up and cache clears.

### 2.2 Service

Each GPU runs one official `vllm serve` process with `--max-num-seqs 1`. The endpoint plugin `livestar_api` adds four routes (`integrations/vllm_livestar/livestar_vllm_service/plugin.py`):
- `GET /v1/livestar/info`: identity and capabilities;
- `POST /v1/livestar/generate`;
- `POST /v1/livestar/beam_search`;
- `POST /v1/livestar/cache/clear`.

**Requests** carry exact token IDs plus images.
- An image already in the multimodal cache is sent by its uuid alone.
- The client checks that the server's expanded prompt IDs equal its own.
- A score request whose caption rows were hidden by a prefix-cache hit is re-sent with `skip_reading_prefix_cache` (`inference/backends/qwen3vl_vllm.py`).

**Cache clears.** The prefix cache is cleared before every video. The multimodal cache is also cleared at run boundaries (`integrations/vllm_livestar/livestar_vllm_service/serving.py`). Services stay loaded between runs.

### 2.3 LiveStar-8B on vLLM

LiveStar-8B is InternViT-300M plus InternLM2.5-7B, fine-tuned with every frame merged from 256 to 16 tokens by ToMe. vLLM's InternVL model has no merge step.

The model plugin subclasses vLLM's InternVL and inserts the ToMe merge between `pixel_shuffle` and the projector `mlp1`, where the HF code has it (`integrations/vllm_livestar_model/livestar_vllm_model/model.py`).
- The merge is 256 → 128 → 64 → 32 → 16, by bipartite soft matching with size-weighted averaging.
- Its port is tested bit-identical to the HF `merge_tokens`.
- Each frame merges alone, so its tokens never depend on its neighbours, and the prefix cache can reuse them across requests.

## 3. Top-k NLL-rise gate

### 3.1 Reference (arming)

Let c = (c_1, …, c_n) be the caption born at frame t₀. Right after generating it, the client scores c with the **self-check** request (`inference/streaming_infer.py`). This is the gate request of frame t₀ itself:
- c is already the last history turn;
- the question repeats frame t₀, so the image is sent twice;
- c is teacher-forced again as the answer.

The per-token negative log-likelihoods are stored as the reference:

  ref_i = −log p(c_i | c_<i, ctx_self(t₀)),  i ∈ span(c).

The reference stays fixed for the caption's lifetime. It is not refreshed on silent frames, or when STM pruning thins the active clip (`inference/streaming_gate.py`).

### 3.2 Statistic

At every later frame t, the gate request scores the same tokens in the context of frame t:
- ℓ_i(t) = −log p(c_i | c_<i, ctx(t)) (prompt logprobs, no decoding);
- r_i(t) = ℓ_i(t) − ref_i.

Let P be the scored positions whose token is not special. Then:

  S_k(t) = mean of the k largest r_i(t), i ∈ P;  **fire ⇔ S_k(t) > θ**.

(`inference/gate_core.py`, `inference/streaming_gate.py`.) The B configuration uses k = 1, so S_1(t) = max_{i∈P} r_i(t): the largest per-token surprise increase on the active caption.

**Motivation.** When one entity or action in the caption stops matching the stream, only the tokens that name it become surprising. A sentence mean dilutes that rise by the caption length; the maximum does not.

The gate also records the position of the maximal token, backed off to its word start. This is trace only; it does not affect any decision.

### 3.3 Relation to LiveStar's SVeD gate

LiveStar's response-silence gate fires when ppl_t > α · ppl_ref, the **mean-ppl-rise gate**. Taking logs:

  log ppl_t − log ppl_ref = mean_i r_i(t) > ln α.

So SVeD is the same family with k = n, the whole span, and θ = ln α. In the code, k = 0 selects that path (`inference/streaming_gate.py`). This is arm A in the result records.

Arm A must set α with `--gate-alpha`. With `--gate-k 0`, a `--gate-theta` value passes validation but is ignored, and the gate falls back to `--alpha` (`inference/streaming_config.py`).

### 3.4 Scored span and special tokens

| backbone | scored span | top-1 statistic sees |
|---|---|---|
| Qwen3-VL | caption tokens only; `<\|im_end\|>` is not scored | caption tokens |
| InternVL3, LiveStar-8B | caption tokens + `<\|im_end\|>` | caption tokens; `<\|im_end\|>` is masked as special |

- The special set is the tokenizer's special IDs and the added-token range, plus the thinking tags on Qwen3-VL (`--gate-exclude-special`, on by default in the vLLM driver).
- The mean-ppl-rise gate does not apply the mask.
- The top-k gate requires the scored span to have the reference's length; otherwise it raises `TokenIdentityError`. Both requests score the same caption, so a length change would mean the tokenization drifted.

### 3.5 Threshold calibration

θ is in nats and differs by backbone and caption instruction. Calibrate it on a
caller-supplied validation set, then use the same value for the run.

A → B changes both prompt and gate for Qwen3-VL/InternVL3, while LiveStar keeps
its native prompt.

## 4. Caption request

This section describes configuration; it adds no mechanism. Sampling (`inference/backends/qwen3vl_vllm.py`; the InternVL backend is the same at `inference/backends/internvl3_vllm.py`):

| setting | value |
|---|---|
| decoding | greedy, temperature 0 |
| maximum length | 64 tokens (`--max-new-tokens`) |
| repetition penalty | 1.05; vLLM applies it to prompt tokens too, so words already in the history are penalised |
| stop tokens | `<\|im_end\|>`, `<\|endoftext\|>` (Qwen3-VL) |
| bad words | the structural special tokens (24 single-token words on Qwen3-VL) |

**Instruction for Qwen3-VL and InternVL3** (`evaluate/prompts/qwen3vl_1s_syntax_detail.txt`):

> You are an expert in real-time streaming video description. I will provide video frames sequentially, and you need to comprehend each frame's content in real-time while dynamically generating concise descriptions. Use transitional phrases to maintain textual coherence and avoid repeating already described content. Each description must be exactly one concise sentence about what is happening in the current frame. Use subject-verb-object word order and retain the key visible details, including relevant objects and interactions.

**Instruction for LiveStar-8B.** It keeps its native instruction, which is the first three sentences above (`evaluate/prompts/qwen3vl_origin.txt`, identical to `streaming_infer.TASK_PROMPT`).

## 5. Temporal speculative decoding

Captions are generated only at fires. Two properties of the stream make
drafting worthwhile:
- consecutive captions describe overlapping scenes;
- the request's own history already contains the earlier captions verbatim.

Temporal speculative decoding drafts from that text and verifies the drafts inside the official vLLM engine. No draft model is involved.

### 5.1 Verification

At a decode step with drafts d_1 … d_K, one forward pass over the last emitted token and the K drafts gives the target's greedy tokens a_1 … a_{K+1}.
- Let m be the number of leading positions with d_j = a_j.
- The step emits a_1 … a_{m+1}: the matched drafts, then one correction token (or the bonus token, if all K drafts matched).

Every emitted token is the target's argmax given exactly the tokens emitted before it. Repetition penalty and bad words are applied at each draft position, with the preceding drafts as history. In exact arithmetic the output therefore equals plain greedy decoding, whatever the drafts are. Drafts change only how many target tokens one forward pass yields.

**Numerical caveat.** A batched `(K+1)`-token forward in bf16 can flip
near-tied argmaxes relative to a one-token forward. Such changes can propagate
through later gate decisions and captions. Verify drafted requests against
no-draft requests on the same speculative service, and also record differences
against a separate plain service. The [runtime guide](../integrations/runtime_patches/README.md)
describes regression checks, cache controls and sampler constraints.

### 5.2 Prefix mode

**Draft.** The previous caption's raw generated token IDs, up to 512. The client sends them with each caption request after the first (`inference/streaming_vllm.py`).

**Rule** (`integrations/vllm_livestar/livestar_vllm_service/temporal_proposer.py`):
- The first output token is generated normally.
- While the whole output so far equals the draft's prefix, the next K draft tokens are proposed.
- After the first divergence nothing more is proposed, and the request falls back to plain decoding.

Prefix mode also records the token data used by the Revise fold (§6). Speed and
acceptance depend on the backbone and speaking rate.

### 5.3 Lookup mode (current default: K = 4, n = 1–4)

**Draft.** On the server, the request's own token row: prompt followed by the output so far. The prompt holds every earlier caption in memory as an assistant turn, so names, attributes and phrases recur in it. Client drafts are ignored.

```text
Algorithm 2  Lookup proposal, one decode step (server, per request)
input: token row h = prompt ‖ output so far, length L ; K = 4 ; n_max = 4 ; n_min = 1
 1  for n = n_max down to n_min                          # longest suffix first
 2      s* ← largest s with s + n ≤ L − 1 and h[s : s+n] = h[L−n : L]
 3      if s* exists: d ← h[s*+n : min(s*+n+K, L)] ; break
 4  if no n matched: d ← ()
 5  pad d to K tokens with h[L−1]                         # fixed K slots
 6  verify the K slots as in §5.1
```

- **Recency.** "Largest s" means the most recent earlier occurrence. The condition s + n ≤ L − 1 excludes the suffix itself and requires at least one following token.
- **Scan.** The Triton kernel scans backwards from the end of the row in blocks of 1024 start positions and stops at the first hit (`temporal_proposer.py`; CPU reference `lookup_reference` at `:164-174`).
- **Padding.** A padding token is just another candidate. It is accepted only if it equals the target's argmax, in which case accepting it is correct.
- **Counters.** `num_draft_tokens` counts every verified slot, including padding;
  `num_accepted_draft_tokens` counts accepted draft tokens. Acceptance A/D uses
  those two counters; accepted/generated A/G measures output reuse. State the
  denominator when comparing prefix and lookup, whose proposal counts differ.

**Example**, with words standing in for tokens:

| | tokens |
|---|---|
| earlier caption in the prompt | … `a man in a red shirt kicks the ball toward the goal .` |
| output so far | `the man in a red shirt` |
| longest matching suffix (n = 4) | `in a red shirt` |
| proposal (K = 4) | `kicks the ball toward` |
| target writes `kicks the ball` and then `into` | 3 drafts accepted, then the correction `into`: 4 tokens from one forward pass |

### 5.4 Fixed slots and runtime execution

The lookup implementation keeps each generation verification step at a fixed
`K+1`-token shape, using the padding in §5.3. It avoids synchronizing the host
to trim a partial draft block, preserves asynchronous scheduling and permits
a uniform FULL CUDA graph. Gate score requests with prompt logprobs reserve no draft slots. Sampled
lookup uses native rejection sampling.

Single-token bad words use a cached-index `index_fill_` mask per request;
multi-token words retain the per-position prefix check. Penalties and
exclusions are applied at every verification position using its preceding
tokens. K and n are serving parameters, not quality guarantees.

**What the runtime changes.** The serving runtime is an isolated vLLM worktree pinned to `58ad1f3b89`. The patch is `integrations/runtime_patches/livedraft-vllm.patch`; the proposer itself is the plugin class `TemporalProposerGPU` (`temporal_proposer.py`).

| patched file | change |
|---|---|
| `config/speculative.py`, `config/vllm.py` | method `temporal_gpu`; `temporal_lookup` with `prompt_lookup_min/max`; validation |
| `v1/core/sched/async_scheduler.py` | Slot reservation. Lookup: K per generation step, including sampled generation. Prefix: 0 once the draft has diverged or run out. |
| `v1/core/sched/scheduler.py`, `v1/outputs.py` | No fake drafts on the first decode step; metrics count the slots actually verified |
| `v1/worker/gpu_model_runner.py` | Instantiates the proposer; skips trimming and sync; adds a FULL graph for 1-token steps |
| `v1/sample/ops/bad_words.py` | Vectorized single-token bad words; applies to the plain path too |
| `model_executor/models/qwen3_vl.py` | Clears DeepStack buffers inside the CUDA graph. Before this fix, visual features from a prefill leaked into later decode steps. |

**Launch.** `TEMPORAL_K=4 TEMPORAL_LOOKUP=1,4` (`shell/scripts/qwen3vl_temporal_service.sh`). Without `TEMPORAL_LOOKUP` the same runtime serves prefix mode, and `TEMPORAL_K=0` serves plain decoding.

**Restrictions:**
- greedy explicit prefix drafts; lookup also supports sampled generation;
- one sequence per GPU (`--max-num-seqs 1`);
- no tensor, pipeline or data parallelism;
- Qwen3-VL or an InternVL model whose text config is InternLM2 (InternVL3-9B, LiveStar-8B);
- Qwen3.5 is supported by the unified `livedraft-vllm.patch` (see [STREAMING_CLIENT.md#qwen35](STREAMING_CLIENT.md#qwen35) for GDN block-size and cache settings).

## 6. Agreement-Gated Revision

**Problem.** When an ongoing event unfolds across frames, regeneration often refines only the tail of the current live draft while preserving its opening. Appending every update produces near-duplicate lines.

**Online revision (default `public-clip`) vs. offline fold.**
- In the default online `public-clip` mode (`inference/public_history_session.py`, `inference/public_history_memory.py`), when $\rho(y, y') \ge \gamma$, $y'$ replaces $y$ in place in both the delivered output $\mathcal{Y}_t$ and the model's conditioning history $\mathcal{H}_t$, and reference surprisals $s^0$ are recomputed under the updated history.
- In the optional offline fold (`inference/revise.py`, `evaluate/vllm_eval/derive_revise.py`), the same LCP rule is applied post hoc to saved raw fires without altering $\mathcal{H}_t$, STM, or gate decisions.

### 6.1 Evidence

Every fire after the first, in a temporal run (`--vllm-spec-decode temporal`,
in either lookup or prefix mode), has a ratio:

  ρ_i = LCP(prev_i, new_i) / |prev_i|

- prev_i: the previous fire's raw generated token IDs (≤ 512);
- new_i: this fire's raw generated token IDs;
- LCP: the length of the longest common token prefix (`inference/revise.py`).

The count includes the first token, which is generated normally, any bonus token and the stop token. It is therefore not vLLM's block acceptance rate.

The ratio is recorded with provenance `vllm_temporal_target_prefix_v1`. The derivation recomputes it from the stored IDs and refuses any mismatch.

### 6.2 Rule

```mermaid
flowchart LR
    F["Fire i<br/>time t_i, caption x_i"] --> R{"scored fire<br/>and ρ_i ≥ r ?"}
    R -- "yes: revise" --> V["Rewrite the last line with x_i<br/>keep t_start, set t_final = t_i"]
    R -- "no: append" --> N["New line<br/>t_start = t_final = t_i"]
```

```text
Algorithm 3  Revise fold, one video (offline)
input: fires (t_i, x_i, reason_i, ρ_i) in time order ; threshold r ∈ [0, 1]
 1  lines ← []
 2  for each fire i
 3      if lines ≠ [] and reason_i = scored and ρ_i ≥ r
 4          last line: text ← x_i ; t_final ← t_i ; n_revisions += 1    # t_start unchanged
 5      else
 6          append line (t_start = t_i, t_final = t_i, text = x_i)
 7  return lines
```

Because a revise replaces the line's text, the previous caption is always the text of the last line. A run of revises keeps rewriting the same line. With r = 0.1, a fire revises when it reproduces at least the first 10% of the previous caption's tokens verbatim.

### 6.3 Timing readings

A folded line has two times. The scorers read one of three timings:
- **start**: when the line first appeared (retrospective);
- **final**: when its last rewrite landed;
- **parent**: the folded text, timed by every raw fire of the parent run. A revised line still counts as a response, so the fold stays at the parent's TimCover. This is the most favourable reading for the fold, and it is reported only next to the final reading.

## 7. Configuration summary and limitations

| | Qwen3-VL-8B-Instruct | InternVL3-9B | LiveStar-8B |
|---|---|---|---|
| `--backend` | `qwen3vl` | `internvl3` | `livestar_vllm` |
| gate | top-1 NLL rise, specials excluded (§3) | same | same |
| θ grid | §3.5 | §3.5 | §3.5 |
| caption instruction | one-sentence (§4) | one-sentence | native |
| tokens per frame | 252 | 256 | 16 (ToMe) |
| `--l-max` (STM budget) | 2520 (driver default) | 2520 (driver default; 2560 for 10 full frames) | 160 (required; 2520 exceeds the 32-image limit) |
| caption decoding | greedy, 64 tokens, repetition penalty 1.05 | same | same |
| speculative decoding | lookup, K = 4, n = 1–4 | lookup / prefix | lookup / prefix |
| revision | online `public-clip` (default, γ = 0.1) or offline fold | same | same |

For Qwen3.5's non-thinking policy, GDN state handling, block sizes and cache
constraints, use the [streaming guide](STREAMING_CLIENT.md#qwen35) and
[patch README](../integrations/runtime_patches/README.md).

Greedy output is not bitwise stable across batch shapes: speculative
verification and prefix caching can flip bf16 near-ties. The runtime requires
one sequence and one GPU per worker.

## Code map

| mechanism | code |
|---|---|
| Per-frame loop, arming, fire / silent branches | `inference/streaming_infer.py` |
| Request context (history, question, frame marker) | `inference/streaming_infer.py`; `inference/streaming_vllm.py` |
| Short-term memory | `inference/tshm.py` |
| Gate statistic | `inference/gate_core.py` |
| Gate arm / decide | `inference/streaming_gate.py` |
| Threshold resolution | `inference/streaming_config.py` |
| Score / generate requests (Qwen3-VL) | `inference/backends/qwen3vl_vllm.py` |
| Score / generate requests (InternVL3, LiveStar-8B) | `inference/backends/internvl3_vllm.py` |
| vLLM session bridge, temporal draft and evidence | `inference/streaming_vllm.py` |
| Causal arrivals and clock | `inference/streaming_arrival.py` |
| Client driver, defaults, FPS | `evaluate/vllm_eval/eval_qwen3vl_vllm.py` |
| Endpoint plugin | `integrations/vllm_livestar/livestar_vllm_service/plugin.py`, `serving.py` |
| Prefix and lookup proposers | `integrations/vllm_livestar/livestar_vllm_service/temporal_proposer.py` |
| vLLM patch | `integrations/runtime_patches/livedraft-vllm.patch` |
| Service launcher | `shell/scripts/qwen3vl_temporal_service.sh` |
| LiveStar-8B model plugin (ToMe) | `integrations/vllm_livestar_model/livestar_vllm_model/{model,tome,checkpoint}.py` |
| Revise fold | `inference/revise.py` |
| Fold derivation and scoring | `evaluate/vllm_eval/derive_revise.py`, `evaluate/vllm_eval/score_revise.py`, `report_temporal_results.py` |
