# IDP-FluxCNO (v1 archive)

Исследовательский прототип **IDP-FluxCNO** на JAX: дифференцируемое Monolithic Convex Limiting (MCL) + нейрооператоры потоков для **2D сжимаемых уравнений Эйлера** и **2D уравнений мелкой воды (SWE) с сухими фронтами и батиметрией**.

> **Полный сводный отчёт по всем экспериментам (включая аудит математики и стресс-тесты Рецензента №2):** [ALL_EXPERIMENTS_IDP_FLUXCNO.md](ALL_EXPERIMENTS_IDP_FLUXCNO.md)

## Что сохранено в теге `v1`
- **`src/idp_fluxcno/`** — ядро:
  - `euler.py` — GP (2016), гибридный квадратный решатель `solve_alpha_hybrid`, окрестностный MCL Кузьмина (2020) и парный режим для A/B, энтропийный ограничитель Тадмора.
  - `swe.py` — гидростатическая реконструкция Audusse (2004), точные исходящие коэффициенты (`h >= 0` без клиппинга), `swe_step_recon_mcl_rk2`.
  - `spectral.py` — ячейко-центрированный фазово-согласованный `fft_resize_2d` и антиалиасинговые активации.
  - `models.py` — `FluxCNO`, `FluxUNet`, `FluxFNO`, `HybridLocalCNO`, `LocalMLP2D`, `UnconstrainedCNO`, `FluxNetLAP` (Lan et al. 2026).
  - `flux_ops.py`, `baselines.py`, `datasets.py`, `metrics.py`.
- **`math_audit/`** — независимый аудит `M1–M7` (`verify_all_math.py`, `math_audit_results.json`).
- **`tests/test_stage0_gates.py`** — гейты Этапа 0 (`20/20` базовых, `7/7` на v2 MCL с `test_gate_09_convergence_orders_eoc`).
- **`experiments/`** — все скрипты локальных и Colab Tesla T4 прогонов (`run_colab_suite.py`, `run_colab_v2_gaps.py`, `run_reviewer2_audit.py`, `run_task2_and_task4.py`, `run_local_cpu_ab.py`, `make_plots.py`).
- **`*.json` / `results_colab_v1_full_log_summary.md`** — сохранённые метрики всех завершённых прогонов.
- **`kaggle_v2/`** — бандл и скрипт для Kaggle T4.
- **`idp_fluxcno_src.zip`, `idp_fluxcno_v2_src.zip`, `idp_fluxcno_r2.zip`** — архивные снапшоты исходников по этапам v1 / v2 / r2.

*(Бинарные веса моделей в Colab-прогонах не сохранялись на диск — все эксперименты воспроизводятся через скрипты выше.)*
