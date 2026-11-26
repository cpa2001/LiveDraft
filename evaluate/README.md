# evaluate/

Evaluation code, one Python package. Run every entry point from the repository root as a module:

```bash
python -m evaluate.<package>.<module> --help
```

`evaluate/__init__.py` puts `inference/` on `sys.path`; that directory is an HF remote-code folder, not a package, and its modules are imported by bare name. Shared input/result locations live in `evaluate/common/paths.py`.

| package | contents |
|---|---|
| `vllm_eval/` | Streaming on vLLM (see [docs/STREAMING_CLIENT.md](../docs/STREAMING_CLIENT.md)). Modules: `eval_qwen3vl_vllm` (client driver for `qwen3vl` / `internvl3` / `livestar_vllm`), `run_temporal_grid` (frozen job list per endpoint), `prepare_qwen3vl_arrivals` and `audit_qwen3vl_frame_times` (frame evidence), `benchmark_temporal` (fixed-request timing replay), `derive_revise` and `score_revise` (Revise fold, source-time Tim*), `report_temporal_results` (campaign data and comparisons), `qwen3vl_vllm_service` (client service helpers), `wm_sweep` (shard merge and metric helpers). |
| `omnistar/` | OmniStar-RNG. Modules: `eval_omnistar_rng` / `eval_omnistar_rng_pro` (LiveStar / LiveStarPro HF drivers), `score_rng` (paper metrics), `collect_rng_report`, `plot_rng_results` (OmniStar main figures and final FPS/acceptance figures), `score_content_form_session` (Content / Form judging), `score_semcor_sumfluen`, `score_allresp_session` and `build_sumfluen_allresp_pairs` (paper SemCor / SumFluen judging), `index_judge_sessions`, `anticipation_oracle`. |
| `livesports_cc/` | LiveSports-3K-CC: prepare, generate (HF and vLLM), validate, merge, judge, report. |
| `livingscreen/` | LivingScreen streaming GUI-agent evaluation; the read-only report entry point is `python -m evaluate.livingscreen.read_results`. |
| `sentinel/` | Shared streaming agent and screen-session helpers used by `gameworld-release/`. |
| `common/` | Shared IO and resume (`eval_io`), timers (`eval_timing`), rate matching and bands (`pareto_common`), result parsing (`eval_infer_result`), paths. |
| `prompts/` | `qwen3vl_1s_syntax_detail.txt` (structured live-captioning prompt for Qwen3-VL, InternVL3, and Qwen3.5) and `qwen3vl_origin.txt` (original LiveStar prompt). Pass one with `--task-prompt-file`. |

Figure and report inputs are supplied by the caller for each run.
`report_temporal_results` and `livesports_cc.report_cc_curves` export data and
comparison tables only; serialization is in `common/plot_data.py`. The CC reporter
writes model JSON/CSV and `analysis/` under `--out`, with no drawing or `--redraw`.

Saved results are written to caller-supplied output directories.
