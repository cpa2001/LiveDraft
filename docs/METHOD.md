# Method: Speculative Revision for Streaming Vision-Language Inference

LiveDraft reformulates streaming vision-language inference as **speculative
revision** through a training-free **verify-then-revise** loop. Rather than
decoding every update from scratch and committing outputs permanently
(*trigger-then-decode*), LiveDraft maintains the active output as a revisable
**live draft** $y$, verifies it against each incoming observation in a single
parallel forward pass, and regenerates only when new evidence refutes it.

Each step combines three coupled operations over the conditioning history
$\mathcal{H}_t$ and delivered output $\mathcal{Y}_t$:

1. **Token-Level Verification** (`inference/gate_core.py`, `inference/streaming_gate.py`)
2. **Self-Speculative Regeneration** (`inference/streaming_vllm.py`, `integrations/vllm_livestar/livestar_vllm_service/temporal_proposer.py`)
3. **Agreement-Gated Revision** (`inference/revise.py`, `inference/public_history_session.py`, `inference/public_history_memory.py`)

See [STREAMING_CLIENT.md](STREAMING_CLIENT.md) and [REPRODUCTION.md](REPRODUCTION.md)
for serving and evaluation commands.

---

## 1. Execution Loop (Algorithm 1)

At each observation $v_t$, LiveDraft maintains the conditioning history
$\mathcal{H}_t$, the output $\mathcal{Y}_t$ ending in the current live draft
$y$, and the per-token reference surprisals $s^0$ recorded when $y$ was
generated at step $t_0 < t$:

```text
Input: VLM p_θ, thresholds θ and γ, proposal length K, n-gram order h <= 4
State: history H, output Y with live draft y, reference surprisals s^0

For each incoming observation v_t:
    Append v_t to H.
    If a live draft y exists:
        Score y under X_t in one parallel pass (teacher forcing):
            r_i = s_i(t) - s_i^0   for each non-special token y_i
        If max_i r_i <= θ:
            HOLD (return; y and s^0 remain unchanged)

    Regenerate y' via self-speculative greedy decoding under X_t:
        Retrieve trailing h-gram proposals (h in {4, 3, 2, 1}) from w = [X_t; u]
        Verify up to K proposal tokens in parallel per step; accept matching prefix + 1 token.

    If y exists and LCP(y, y') / |y| >= γ:
        REVISE: replace y by y' in both H and Y (keep t_start, update t_end = t)
    Else:
        COMMIT: finalize y (if any) and append y' to both H and Y (t_start = t_end = t)

    Set y <- y' and record reference surprisals s^0 of y' under X_t.
```

Existing write-once policies are special cases of this loop: per-frame decoding
sets $\theta = -\infty$, $\gamma > 1$, $K = 0$, and perplexity-based
trigger-then-decode replaces the max test $G_1$ with the mean test $G_n$ under
$\gamma > 1$, $K = 0$.

---

## 2. Token-Level Verification
Let $s_i(t) = -\log p_\theta(y_i \mid X_t, y_{<\,i})$ denote the surprisal of
token $y_i$ under context $X_t$. When $y$ is generated at step $t_0$, LiveDraft
records its reference surprisal via a self-check scoring pass under the same
positional layout:

$$
s_i^0 = s_i(t_0) = -\log p_\theta(y_i \mid X_{t_0}, y_{<\,i}).
$$

At each subsequent step $t > t_0$, one parallel forward pass computes the
per-token surprisal increase (log-likelihood ratio):

$$
r_i(t) = s_i(t) - s_i^0 = \log \frac{p_\theta(y_i \mid X_{t_0}, y_{<\,i})}{p_\theta(y_i \mid X_t, y_{<\,i})}.
$$

Special tokens (such as chat-template delimiters and end-of-turn markers) are
excluded. Let $G_k(t) = \frac{1}{k}\sum_{j=1}^k r_{(j)}(t)$ denote the mean of
the $k$ largest token increases. LiveDraft uses the **max test** ($k = 1$):

$$
G_1(t) = \max_i r_i(t) > \theta.
$$

### Relation to Perplexity-Ratio Triggers

At the opposite extreme ($k = n$), $G_n(t) = \log \text{PPL}_t(y) - \log \text{PPL}_{t_0}(y)$, so thresholding $G_n$ at $\log \alpha$ recovers
the sequence-level perplexity ratio $\text{PPL}_t(y) / \text{PPL}_{t_0}(y) > \alpha$
used by prior streaming VLMs. When a localized scene change increases the
surprisal of $m$ out of $n$ tokens by $\Delta$, the mean test dilutes the signal
by $m / n$, whereas $G_1 = \Delta$ remains invariant to draft length $n$.
Anchoring $s_i^0$ at generation time $t_0$ lets gradual visual changes
accumulate across frames, keeping the refutation rate from scaling linearly
with the input frame rate.

---

## 3. Self-Speculative Regeneration

When verification refutes $y$, much of the prefix and recurring entity/scene
phrases often remain valid under $X_t$. Without an external draft model,
LiveDraft retrieves $K$-token proposals directly from the active request
$w = [X_t; u]$ (history $\mathcal{H}_t$ followed by partial output $u$) by
finding the most recent earlier occurrence of the trailing $h$-gram:

$$
j^* = \max \{ j < |w| : w_{j-h+1:j} = w_{|w|-h+1:|w|} \},
$$

decrementing $h \in \{4, 3, 2, 1\}$ until a match is found, and proposing
$d = w_{j^*+1 : j^*+K}$ (default $K = 4$ on OmniStar-RNG and agents; $K = 8$ on
LiveSports-3K for Qwen3-VL-8B, InternVL3-9B, and LiveStar-8B, and $K = 4$ for
Qwen3.5-9B).

In a single parallel forward pass over $[u; d]$, the target model evaluates
greedy predictions $\hat{y}_j = \arg\max_w p_\theta(w \mid X_t, u, d_{<j})$ for
$j = 1, \ldots, K+1$, accepting $a = \max\{j \le K : d_{1:j} = \hat{y}_{1:j}\}$
proposal tokens plus one correction or bonus token $\hat{y}_{a+1}$:

$$
u \leftarrow [u;\, d_{1:a};\, \hat{y}_{a+1}].
$$

Because every accepted token matches the target model's greedy choice on the
exact prefix (with identical repetition penalty and stop criteria), regeneration
is lossless under exact arithmetic (note that bf16 batched verification can flip
near-ties). An optional explicit-prefix proposer mode is also supported in
`temporal_proposer.py`.

---

## 4. Agreement-Gated Revision and Memory

Once $y'$ is generated, LiveDraft computes normalized prefix agreement over raw
generated token IDs:

$$
\rho(y, y') = \frac{\text{LCP}(y, y')}{|y|}, \qquad
a_t = \begin{cases}
\text{Revise}, & \rho(y, y') \ge \gamma, \\
\text{Commit}, & \rho(y, y') < \gamma.
\end{cases}
$$

- **Online revision (default `public-clip` mode, matching the paper):**
  When $\rho(y, y') \ge \gamma$ (default $\gamma = 0.1$), **Revise**
  replaces $y$ with $y'$ in place in both $\mathcal{Y}_t$ and $\mathcal{H}_t$
  (keeping $t_{\text{start}}$ and updating $t_{\text{end}} = t$), so subsequent
  generations condition on the corrected output and superseded caption tokens
  are freed from the short-term memory budget (`inference/public_history_session.py`,
  `inference/public_history_memory.py`). Otherwise **Commit** finalizes $y$
  and appends $y'$ as a new live draft.
- **Short-term memory compression (`inference/tshm.py`):**
  Retained frames and captions are bounded by `--l-max` (driver default 2520 —
  10 frames at 252 tokens/frame for Qwen3-VL / Qwen3.5, or pass `--l-max 2560`
  for 10 full 256-token InternVL3 frames; `--l-max 160` is required for
  ToMe-merged LiveStar-8B). When over budget, oldest clips prune frames
  above median perplexity (keeping at least one frame per clip) and then evict
  oldest closed clips; the active clip is never evicted as a whole.
- **Optional offline fold (`inference/revise.py`, `evaluate/vllm_eval/derive_revise.py`):**
  For ablations on saved raw fires without modifying $\mathcal{H}_t$, the same
  LCP rule can be applied offline as a post-processing pass.

---

## 5. Online Revision Modes and Ablation Flags

`livedraft-vllm` and `livedraft-livesports` default to `--history-session public-clip`,
`--model-kind instruct`, `--vllm-spec-decode temporal`, `--gate-k 1`, and
`--revision-ratio 0.1`, implementing Algorithm 1 of the paper.

### History Session Modes

| Flag (`--history-session`) | Model conditioning history $\mathcal{H}_t$ | STM caption token accounting |
| --- | --- | --- |
| `public-clip` *(default)* | Replaces $y$ with $y'$ in place on **Revise**; later drafts condition on the corrected output | Charges all retained frames plus only the latest caption of each public line |
| `public` | Same revised prompt projection as `public-clip` | Retains raw-clip caption token charges (ablation mode) |
| `inference` | Appends every regeneration without rewriting $\mathcal{H}_t$ | Retains raw-clip caption token charges (write-once history ablation) |

Raw frames, Peak-End pruning, oldest-clip FIFO eviction, and finalize-time
caption charging remain identical across modes. After an in-place revision, the
reference surprisal $s^0$ of $y'$ is scored under the updated $\mathcal{H}_t$.

### Ablation Flags

Run ablations as independent online runs (changing any flag updates the resume
semantic hash):

- `--gate-k 1|2|4` (or `--gate-k 0 --gate-alpha <alpha>` for the mean-test baseline)
- `--revision-ratio 0.1|0.2|0.3` ($\gamma \in [0, 1]$)
- `--revision-off` (disables in-place overwriting while preserving verification evidence)
- `--vllm-spec-decode off|temporal` (disabling speculation produces explicit `spec_disabled` append events)

Raw regeneration events (`fires`), measured timings, and audited delivered lines
(`public_lines`) are all saved in the output directory. `eval_histories_public_budget`
remains available as a compatibility CLI wrapper.

Note: Interactive GameWorld agents use their own action-history policies under
`gameworld-release/` and do not apply commentary `public-clip` caption
overwriting.

---

## 6. Paper-to-Code Glossary

Several code names predate the paper. The table maps them to the terms used in
the paper.

| Code name | Paper term | Notes |
| --- | --- | --- |
| `gate`, `--gate-theta`, `streaming_gate.py`, `gate_core.py` | Token-level verification, threshold $\theta$ | `--gate-k 1` is the max test $G_1$; `--gate-k 0 --gate-alpha` is the perplexity-ratio baseline |
| self-check, arming | Reference surprisals $s^0$ | Scored once when a draft is generated |
| `temporal`, `TEMPORAL_K`, `--vllm-spec-decode temporal` | Self-speculative regeneration, proposal length $K$ | `TEMPORAL_K=0` disables speculation (the vLLM trigger-then-decode baseline) |
| lookup mode, `TEMPORAL_LOOKUP=1,4` | $n$-gram lookup over $w = [X_t; u]$, $h \in \{4,3,2,1\}$ | `temporal_proposer.py` |
| `public-clip`, `--revision-ratio` | Agreement-gated revision, threshold $\gamma$ | Default online mode |
| fires | Regenerations (refuted drafts) | Saved per run |
| `public_lines` | Delivered output $\mathcal{Y}_t$ | What the user sees |
| `tshm.py`, STM, `--l-max` | Short-term memory budget of $\mathcal{H}_t$ | |
| `livestar_vllm_service`, `/v1/livestar/*` | LiveDraft vLLM plugin and endpoints | Named after the first backbone it served; it serves every backbone |
| `livestar_vllm_model` | LiveStar-8B model registration for vLLM | Only needed for LiveStar-8B |
| LiveStarPro | Official LiveStar Hugging Face runtime (baseline) | |
| vLLM (system) | Trigger-then-decode on the same vLLM runtime (baseline) | |
| Native (harness) | Unmodified benchmark harness on clean upstream vLLM (agent baseline) | |
| `TimCover`, `TimRedun` | Event coverage, temporal redundancy | OmniStar-RNG timing metrics |
