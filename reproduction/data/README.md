# Shipped Result Data

Every file in this directory corresponds directly to a table or figure in the
paper and supplementary material:

| File | Paper Reference | Contents |
| :--- | :--- | :--- |
| `omnistar_main_table.csv` | Table 1 | OmniStar-RNG comparison at matched `TimCover = 0.82` (FPS, lag, five judged dimensions, `TimRedun`) |
| `omnistar_ablation_table.csv` | Table 2 | Component ablation on LiveStar-8B at `TimCover = 0.82` |
| `omnistar_same_cover_082.csv` | Tables 1 & 2, Fig. S1 | All variants (`LiveStarPro`, `vLLM`, `LiveDraft w/o revision`, `γ ∈ {0.1, 0.2, 0.3}`) at `TimCover = 0.82` |
| `omnistar_verification_ablation.csv` | Supp. Table S2 | Sparse verification statistics (`top-4`, `top-2`, `max`) on Qwen3-VL-8B at `TimCover = 0.78` |
| `omnistar_sampling_rate.csv` | Supp. Table S3 | Input sampling-rate scaling (1, 2, 4 FPS) on Qwen3-VL-8B |
| `omnistar_speed_quality.json` | Figure 3 | Processing FPS and mean judged score curves vs. `TimCover` |
| `omnistar_quality_dimensions.json` | Supp. Figure S1 | Five-dimension judged quality curves vs. `TimCover` |
| `livesports_firematched.csv` | Table 3, Supp. Table S1 | LiveSports-3K pairwise win rates (%), FPS, and words per event across four backbones |
| `application_results.csv` | Tables 4 & 5 | LivingScreen GUI-agent (3-run mean ± std) and GameWorld real-time game-agent summaries |

All cross-file consistency invariants are verified automatically by
`tests/test_reproduction_results.py`.
