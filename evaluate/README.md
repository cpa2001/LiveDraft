# Evaluation

Run every script from the repository root as a module. `--help` lists its options.

```bash
python -m evaluate.<package>.<module> --help
```

| Package | Contents |
| --- | --- |
| `vllm_eval/` | Frame preparation, streaming client on vLLM, timing and revision scores |
| `omnistar/` | OmniStar-RNG: LiveStar and LiveStarPro baselines, timing scores, quality judging |
| `livesports_cc/` | LiveSports-3K: frame preparation, generation, merging, validation |
| `livingscreen/` | LivingScreen: data preparation, native harness (`native_eval`), LiveDraft harness (`harness_eval`) |
| `prompts/` | Task prompts for `--task-prompt-file`: `qwen3vl_origin.txt` (from LiveStar) and `qwen3vl_1s_syntax_detail.txt` |
| `sentinel/`, `common/` | Shared helpers |
