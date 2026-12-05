# PCI-ML Refactoring — Implementation Plan

Status: APPROVED 2026-12-06 (all decisions D1-D9 = recommended defaults)
Baseline commit: 35c52e2 (clean tree at approval time)
Repo: C:/Users/Naim/Desktop/pci-ml
Snapshot (outside repo, beside it): C:/Users/Naim/Desktop/pci-ml-baseline/
This file: temporary location C:/Users/Naim/.opencode/plan/ — Moved to repo catatan/pci-ml-refactoring-plan.md (canonical copy, updated periodically - see Handoff protocol).

---

## Handoff protocol (read first if you are picking this up mid-stream)

1. Implementation step 0: copy this file to <repo>/catatan/pci-ml-refactoring-plan.md and work from there. Note: .gitignore ignores *.md except README.md (!README.md) — use git add -f if committing the plan.
2. After completing each numbered step below: tick its checkbox, append a dated entry to the Progress Log at the bottom (what changed, verifier result, git commit if any), and save.
3. If a step baseline comparison fails, STOP and record the diff in the Progress Log before changing approach.
4. No new dependencies. No type hints anywhere (remove all existing ones — see Step 2). Notebook markdown/UX preserved per Notebook section below.

## Approved decisions

- D1 = default: ONE per-model stage run_model(model, ...) doing tune + repeated CV + final fit. No separate cv/final stages.
- D2 = default: CLI gains SHAP stage (--stage shap, included in --stage all). CLI and notebook call identical stage functions.
- D3 = default: delete memory.py (release()) and its 5 notebook calls.
- D4 = default: notebook cell 11 displays cached figure 01 via Image when artifact exists; computes+saves+shows only when missing.
- D5 = default: notebook cell 22 markdown — update ONLY rows for pci_ml.repeated_cv, pci_ml.model, pci_ml.plots (they describe deleted features); all other markdown byte-identical. catatan/ docs untouched.
- D6 = default: single CLI entry point pci-ml = "pci_ml.repeated_cv:main" in pyproject; delete pci-repeated-cv script and the broken pci_ml:main reference (pci_ml/__init__.py is empty — verified hasattr False).
- D7 = default: single folds.csv at models/<stem>_<tag>/repeated_cv/folds.csv; delete per-model folds.csv copies.
- D8 = default (confirmed with user 2026-12-06): load_data becomes read_excel ONLY. Consequence accepted: --dataset must be .xlsx. Split stage still writes train/test CSVs internally (unaffected). openpyxl is the only Excel engine in deps (no xlrd for .xls, no csv raw input).
- D9 = default: baseline snapshot + verifier OUTSIDE repo at C:/Users/Naim/Desktop/pci-ml-baseline/ (beside repo folder). Nothing of the snapshot is committed.

## Golden baseline values (quick sanity checks; full artifacts in snapshot)

- Split: datasets/pci-ml-26.xlsx, params n_seed=100 test_size=0.2 share_tol=0.01 pci_min=0, first valid seed=39, gap=12.4570, train=939 test=238, tag n100_t0.2_s0.01_p0.
- Features (61): 57 raw distress/severity + TOTAL_DENSITY, TOTAL_L, TOTAL_M, TOTAL_H (order in meta.json / snapshot).
- CV protocol: seed 42, 5 folds x 10 repeats, bin_edges [-1,20,40,60,80,99.999,101].
- Tuned params (tune_iter=20, ParameterSampler seed 42):
  - rf: n_estimators=300 max_depth=20 min_samples_split=2 min_samples_leaf=1 max_features=0.4 max_samples=0.7; tuning_best_mae=5.926499110275901
  - xgb: n_estimators=300 max_depth=5 learning_rate=0.1 subsample=0.6 colsample_bytree=0.7 min_child_weight=3 gamma=0.3 reg_lambda=3; tuning_best_mae=4.494835524874828
  - ann: hidden_layers=(128,64) activation=relu dropout=0.0 learning_rate=0.003 weight_decay=0.0 batch_size=64; tuning_best_mae=4.444380445469493
- Repeated-CV aggregates (mae_mean/mae_sd, rmse_mean, r2_mean, wins):
  - xgb: 4.399317199710895 / 0.17883158128961604, 7.338838790928615, 0.9067336160639277, wins 9; test mae 2.905349816715016 rmse 4.909426689741668 r2 0.9604139908756735
  - ann: 5.083878433276288 / 0.4109160300415853, 8.632896733302182, 0.8707677873280402, wins 1; test mae 3.104968259154248 rmse 4.997182554863783 r2 0.9589861449491531
  - rf: 5.941480520091892 / 0.12418307789297474, 9.11970330765018, 0.856050682255346, wins 0; test mae 3.9522133961732773 rmse 6.212434589515024 r2 0.936612471321808
- Ranking: winner xgb, se=0.05655151144447383, band=4.455868711155369, tie_break=false.
- Artifacts at baseline: models/ + outputs/ = 61 files, 7,811,311 bytes. datasets/MASTER-PCI-ML26.xlsx is referenced nowhere (leave file alone, out of scope).
- Known anomaly: repeated_cv/folds.csv (root, 7231 B) MD5 differs from the 3 identical per-model folds.csv (7502 B). During Step 1, diff them, record which matches regenerated folds_df; verifier compares new root folds.csv against the per-model baseline content.

## Determinism traps — MUST NOT CHANGE (numerical equivalence depends on these)

1. DataSplit.search: iterate seed range(n_seed); GroupShuffleSplit(n_splits=1, test_size, random_state=seed); criteria order (share tolerance, no feature only-in-test, test PCI min <= pci_min); first valid seed wins; gap formula unchanged.
2. cv.py splitter algorithm: NO algorithmic line changes. rng = default_rng(seed + repeat*1000 + attempt); _initial_assignment/_local_search/_loss logic and RNG consumption order untouched. Only type annotations are removed.
3. Tuning: ParameterSampler(search_space, n_iter=tune_iter, random_state=seed); candidate iteration order; best_* strict < comparison (first best wins ties); RF/XGB tuning via cross_val_predict(n_jobs=-1); ANN tuning via train_ann per fold with groups.
4. Repeated CV fits: model_seed = seed + (repeat-1)*100 + (fold-1); RF/XGB n_jobs=threads (default 1); ANN epochs=200 patience=15.
5. ANN: build_ann_model torch.manual_seed(seed); variance floor MIN_VARIANCE=1e-2; target standardisation; train_ann validation split rng default_rng(seed) — GROUP mode when groups passed (CV folds), ROW mode when groups=None (final fit only — preserve this asymmetry exactly, now explicit). Early-stop patience/delta 1e-6 unchanged.
6. Final fits: seed=args.seed (42); RF/XGB fit on float64 train arrays; ANN internal float32 casts unchanged.
7. SHAP: explain_model casts test_features to float32; baseline = all-zero row; TreeExplainer (rf/xgb) with feature_perturbation="interventional"; check_additivity=False. Baseline winner is xgb so TreeExplainer path is the verified one.
8. dtype asymmetry kept explicit: fit paths float64, SHAP predict float32.
9. Param-table display: notebook shows params loaded FROM summary.json (hidden_layers renders as [128, 64] list, max_depth null). Do not change display to in-memory tuples.
10. Search spaces: move DEFAULT_SEARCH_SPACES values verbatim into the tuning stage (they are the LIVE spaces used by the baseline tune-stratified run). ANN hidden_layers tuples (128,64) etc. become JSON lists in artifacts — same as baseline.

---

## STEP 0 — Move this plan into the repo [x]
Copy to <repo>/catatan/pci-ml-refactoring-plan.md. Work from that copy henceforth. git add -f if committing (gitignore *.md rule).

## STEP 1 — Baseline snapshot (no repo changes) [x]
Location: C:/Users/Naim/Desktop/pci-ml-baseline/ (create; beside repo).
1. Copy models/, outputs/, datasets/pci-ml-26/n100_t0.2_s0.01_p0/ into snapshot (preserve structure).
2. Write manifest.sha256 (hash of every copied file) + extract notebook stored outputs: parse pci-ml-26.ipynb JSON, dump per-cell stdout text, HTML, and PNG bytes (base64 decode to files) into snapshot/notebook_baseline/cell_XX_*.
3. Diff root folds.csv vs rf/folds.csv; record finding in Progress Log.
4. Write verifier snapshot/verify.py (run with repo venv python, stdlib+numpy+pandas only):
   - Inputs: snapshot dir, repo dir (current outputs).
   - Compare: split train/test CSVs exact row identity; oof_repeat_*.csv (predicted/residual), repeats.csv, *_test_predictions.csv, shap values+rankings CSVs numeric cols via np.allclose(atol=1e-4, rtol=1e-5); summary.json numeric leaves by key path EXCLUDING created_at/updated_at/tuned_at/generated_at/config_hash/format_version; tuned_params best_params exact (incl. list forms) and best_mae allclose.
   - Models: load NEW rf/xgb/ann via new loaders, predict test set from snapshot test.csv features, allclose vs snapshot *_test_predictions.csv predicted column. (Do NOT try loading baseline .pt/.joblib/.ubj with new code.)
   - Figures: existence + PNG dimensions only.
   - Print PASS/FAIL per artifact; exit code non-zero on any FAIL.
5. Smoke-run verifier snapshot-vs-snapshot (same dir) to prove it passes trivially.

## STEP 2 — Mechanical deletions (no behaviour change) [x]
Import smoke check after each file (python -c "import pci_ml.<mod>").
Type hints (constraint: none anywhere):
- cv.py: remove from __future__ import annotations; from typing import Iterable (unused), Sequence; strip annotations on pci_bins, stable_hash, make_repeated_stratified_group_folds, aggregate_repeat_metrics, compute_wins, rank_models_repeated.
- repeated_cv.py: remove from __future__ import annotations.
- Remove unused imports: shutil (repeated_cv.py:14), Iterable (cv.py).
Delete dead legacy (usage count = 1, verified):
- model.py: make_folds, fold_mae_se, rank_models. (score_prediction + mean_fold_mae MOVE to cv.py in Step 3; delete model.py then.)
- plots.py: plot_cv_oof (entire function).
- ui.py: model_comparison_table, model_selection_summary, show_model_comparison, show_repeated_cv_comparison (dead; notebook inlines displays — keep notebook as is for now, Step 5 rewires).
- evaluation.py: cv_metrics, save_eval_inputs, save_cv_predictions, save_cv_outputs, load_eval, cv_predictions_path. (Rest handled Step 3.)
- repeated_cv.py: save_fold_artifacts, assemble_model (dead duplicate). Remove now-unused imports they drag in (repeated_cv_fold_result_path, repeated_cv_fold_predictions_path if unused after).
Fix pyproject (D6): scripts -> pci-ml = "pci_ml.repeated_cv:main" only; remove pci-repeated-cv. NOTE .venv entry point stale until reinstall (uv sync / pip install -e . if needed for testing; module invocation python -m pci_ml.repeated_cv always works).

## STEP 3 — Consolidate paths; dissolve evaluation.py and model.py [x]
- paths.py becomes sole path owner. Keep/add only needed: ROOT_DIR, dataset_stem (or inline Path.stem), split_tag (delegate to DataSplit.make_tag — single definition stays in data.py), figure_path, test_predictions_dir/path, shap_output_dir, model_dir, model_path (absorbs MODEL_SUFFIX dict from evaluation.py), repeated_cv root/model/oof/repeats/summary/folds path helpers WITHOUT smoke param.
- Delete duplicated ROOT_DIR/models_dir definitions in ann.py, random_forest.py, xgboost.py; import from paths.py. Model save/load path fns (rf_path/xgb_path/ann_path) delegate to paths.model_path or are removed in favour of it (pick one; update shap.py MODELS loaders accordingly).
- Move score_prediction, mean_fold_mae into cv.py; update imports (ann.py, random_forest.py, xgboost.py, plots.py, repeated_cv.py). Delete model.py.
- Move save_test_predictions into repeated_cv.py (stage module). read_json: tiny local helper in repeated_cv.py (and inline json.load in notebook-facing loaders). write_json_atomic -> plain write_json (no tmp/replace) in repeated_cv.py; update callers.
- load_repeated_cv_summary / load_repeated_cv_model_summary: keep as thin loaders (notebook uses them) — move to repeated_cv.py, DELETE evaluation.py entirely. Update notebook imports Step 5.
- Delete _missing_artifact_message (references dead --resume); loaders raise FileNotFoundError with stage instruction text without --resume.

## STEP 4 — Rewrite repeated_cv.py as stage module + CLI [x]
Keep filename/module (pci_ml.repeated_cv). Structure:
- Constants: MODEL_NAMES, MODEL_ORDER, FIGURE_NAMES, DEFAULT_SPLIT_PARAMS, DEFAULT_SEARCH_SPACES (verbatim from current file), ANN_EPOCHS=200, ANN_PATIENCE=15.
- now_str() keep. setup_logging DELETE (use print). Verbose per-repeat print lines kept minimal (model repeat fold MAE seconds) — stdout only.
- Stage functions (signatures indicative; semantics mandatory):
  1. ensure_split(dataset, params): gate = datasets/<stem>/<tag>/{train.csv,test.csv,meta.json} all exist -> load_split. Else prepare_data + DataSplit search/write. Returns (train_df, test_df, features, meta). No print-warning/None paths.
     - load_split(dataset, params): direct read_csv x2 + meta.json; raise FileNotFoundError if any missing.
     - prepare_data(dataset) in data.py: load_data -> clean_data -> to_density -> engineer_features; returns (df, features). load_data = pd.read_excel only (D8).
  2. tune_model(model, search_space, X, y, groups, repeats_folds, seed, tune_iter): ParameterSampler verbatim; dispatch best_*_candidate. Returns {model,best_params,best_mae,n_iter,tuning_folds:"repeat_1",tuned_at}.
  3. run_model_stage(model, dataset, params, folds_n=5, repeats_n=10, seed=42, tune_iter=20, threads=1):
     - Gate: if per-model summary.json exists AND contains test metrics AND figure file exists AND model file exists -> return summary (loaded). (Notebook + CLI both use this.)
     - Else: load_split -> arrays float64 -> make_repeated_stratified_group_folds -> folds.csv write (root only, D7) -> tune (gate: tuned_params.json exists -> load it, else tune+write; this file remains the tuning artifact record) -> CV loop per repeat/fold with model_seed formula, in-memory fold frames (NO per-fold files) -> per-repeat OOF CSV write -> assemble repeats_df, aggregate, per_bin/per_road (summarize_group_rows kept) -> plot_repeated_cv figure -> summary.json (params/search_space/tuning_best_mae/aggregate/repeats/per_bin/per_road/artifacts; NO format_version/status/config_hash/wins-store) -> final fit on full train (ANN groups=None explicit row mode; RF/XGB as baseline) -> save model (existing save_* fns) -> test predictions (single predict) -> merge test{mae,rmse,r2} + final_model_path into summary, rewrite summary.json.
     - Constructor dispatch: single fit_predict(model_key, params, Xfit, yfit, Xpred, groups, seed, n_jobs) + make_estimator helper used by BOTH tuning candidates and CV/final. Preserve call-pattern numerics: tuning cross_val_predict n_jobs=-1; CV/final n_jobs=threads. best_*_candidate loops dispatch to shared constructor — or move candidate loops into repeated_cv.py and slim model files to construction+save/load/predict+EXPLANATIONS. Either acceptable; do not change candidate/fold/seed logic. Record chosen placement in Progress Log.
     - DELETE: resolve_model_info dual-mode, build_config, check_or_write_config, stable_hash usage (delete stable_hash from cv.py if unused after — check callers), write_state, prepare_out_dir, total_folds (inline), old assemble_model_summary, old write_top_summary (replaced by compare_stage), run_cv, run_final, --mode/--smoke/--log-level args, smoke argv mangling, main() try/except ceremony (let exceptions raise).
  4. compare_stage(dataset, params, models): load per-model summaries (raise if missing), compute wins WITHOUT mutating inputs (cv.compute_wins refactor: return wins dict; rank_models_repeated adapted), ranking/se/band/tie_break; write top summary.json (winner, se, band, tie_break, ranking[], test_note text kept). Return (ranked, se, band, tie_break).
  5. shap_stage(dataset, params): winner = compare_stage ranked[0]; gate = shap meta+values+type_ranking+figure for winner model_key exist -> return data needed for display, else explain_model (shap.py minus fallbacks) + save_shap_outputs. Return dict with result/type_ranking/engineered/values_table/paths.
     - shap.py edits: _make_explainer: rf/xgb TreeExplainer; ann DeepExplainer wrapped, NO try/except fallback to KernelExplainer. resolve_model: key in MODELS else ValueError listing keys (accept only rf/xgb/ann; delete ALIASES). _normalise_values: squeeze trailing singleton dim only, require ndim==2 else raise. Keep warnings.filterwarnings IProgress line. TYPE_EXPORT_COLUMNS subsetting kept.
- CLI parse_args: --dataset (default pci-ml-26.xlsx), --n-seed/--test-size/--share-tol/--pci-min, --models (default rf,xgb,ann), --folds 5, --repeats 10, --seed 42, --threads 1, --tune-iter 20, --stage {split,models,shap,all} default all. ("models" runs run_model_stage per selected model; "all" = split + models + compare + shap.) main(argv=None) returns 0; if __name__ == "__main__": raise SystemExit(main()). Torch threads: CLI layer sets torch.set_num_threads(threads) only (drop interop try/except).
- data.py edits: delete ModelInput class entirely; DataSplit kept: _try_seed/search unchanged; save() kept; run() kept returning dict with summary string (notebook cell 9 prints it — preserve text format exactly). load_data: pd.read_excel(os.path.join(data_dir, filename)) only (D8). Remove commented-out summary lines in run().
- ann.py edits: train_ann groups explicit (default None ONLY represents final-fit row mode; DELETE degenerate-group silent reset — wrong-length groups already raise; empty valid/train after group split must raise ValueError). fit_ann: valid_features/valid_target required (drop None->train fallback). save_ann: features REQUIRED (drop None default); checkpoint = {model_params, training_params, feature_names, seed, state_dict} only (drop format_version/torch_version/split_tag). training_params epochs_run/best_epoch direct attribute access. load_ann: direct checkpoint indexing; set attrs directly (drop if-key-in loop). best_ann_candidate: remove gc.collect() (keep del). DELETE ann_param_table wrapper (keep ANN_PARAM_EXPLANATIONS).
- random_forest.py/xgboost.py: delete rf_param_table/xgb_param_table wrappers (keep EXPLANATIONS), route paths via paths.py.
- ui.py edits: repeated_cv_metric_line/comparison_table/selection_summary: replace .get(nan) defaults with direct indexing (aggregate and test required — guaranteed post-stage). df_preview: remove None guard. param_table: collapse param_table->build_hyperparameter_table double layer into one function producing identical HTML (verify vs snapshot notebook HTML).
- plots.py edits: keep plot_data_dist + plot_repeated_cv bodies/format EXACTLY (plot_data_dist plt.show() on compute path; plot_repeated_cv plt.close(fig)).
- cv.py edits: strip hints; compute_wins pure (return wins dict, no setdefault mutation); rank_models_repeated computes wins internally, direct aggregate indexing (mae_se required). Delete stable_hash if no callers remain.

## STEP 5 — Notebook rewrite (code cells only) [x]
Preserve: cell order, ALL markdown cells (0 style, 2,3,5,7,8,10,12,14,16,18,20 verbatim; 22 per D5), cell 1 autoreload, display logic/formatting in cells 6,13,15,17,19,21 (same Markdown/HTML/Image calls, same printed line formats).
- Cell 4: keep DATASET/SPLIT_PARAMS/CV_FOLDS=5/CV_REPEATS=10/CV_SEED=42. Delete RUN_CV_IN_NOTEBOOK. Imports: stage functions + display helpers actually used. Remove ALL release() calls notebook-wide (D3).
- Cell 6: df, features = prepare_data(DATASET); print same line; display HTML(df_preview(df)).
- Cell 9: result = ensure_split(DATASET, SPLIT_PARAMS); preserve printed formats: params header lines + summary. ensure_split returns a "summary" string built by callee so cell output matches baseline in each mode: cached -> "Split sudah tersedia: <tag> (test holdout tidak diubah)"; newly made -> DataSplit summary text.
- Cell 11: train_df,test_df,features,meta = load_split(...); arrays as today (float32 casts kept — SHAP depends on float32 test_features). Plot: fig_path = figure_path("01_distribusi_jenis_kerusakan.png",...); if exists: print Plot line + display(Image(filename=str(fig_path), width=1100)); else plot_data_dist(..., save_path=fig_path). Remove old hard-raise on incomplete CV_SUMMARY. Keep printed lines Split terpilih / Train / Test / Protokol CV with identical formats; protocol values from constants CV_FOLDS/CV_REPEATS/CV_SEED (5/10/42).
- Cells 13/15/17 (per model): summary = run_model_stage("rf"/"xgb"/"ann", DATASET, SPLIT_PARAMS, CV_FOLDS, CV_REPEATS, CV_SEED) (gated inside); then EXACT existing prints/displays. Status word: new schema has no status field — derive locally (stage returned => "complete") keeping print format identical. Param table: param_table(summary["params"], summary["search_space"], <MODEL>_PARAM_EXPLANATIONS) with params/search_space FROM summary.json (list-form hidden_layers preserved). Figure: display(Image(filename=str(ROOT_DIR / summary["artifacts"]["figure"]), width=1100)) unchanged.
- Cell 19: ranked,se,band,tie_break = compare_stage(DATASET,SPLIT_PARAMS) (loads summaries, raises if a model stage incomplete — by cell order all 3 done); prints + displays EXACT as today (repeated_cv_selection_summary / repeated_cv_comparison_table; test metrics present post-final).
- Cell 21: out = shap_stage(DATASET,SPLIT_PARAMS); then EXACT existing displays: show_shap_summary(result); plot_distress_type_importance(type_ranking, result["model"], result["baseline_pci"], save_path=paths["type_plot"]); show_shap_tables(type_ranking, engineered). When shap gate hits (cached), rebuild minimal result dict from saved CSVs/meta so displays match: model/explainer/baseline_pci from meta, len(values) from shap_values CSV rows.
- Cell 22 markdown (D5): edit ONLY rows: pci_ml.repeated_cv (remove checkpoint/resume/batas waktu; describe stages), pci_ml.model (delete row; add metrics mention to pci_ml.cv row), pci_ml.plots (remove "performa out-of-fold" phrase), pci_ml.evaluation (delete row), pci_ml.memory (delete row). Third-party table unchanged.
- Edit .ipynb JSON programmatically (indent=1). Clear outputs+execution_count of edited code cells so stored outputs never contradict new code (baseline comparison uses snapshot extracts).

## STEP 6 — Clean-room rerun + verify [x]
1. Move repo models/ outputs/ datasets/pci-ml-26/n100... aside (snapshot exists). Run: .venv/Scripts/python.exe -m pci_ml.repeated_cv --stage all (defaults). Time it (~18 min expected; ANN tuning dominates).
2. Run snapshot/verify.py -> all PASS required. Investigate any FAIL as regression (likely suspects: dtype, n_jobs, RNG touched, tuple/list param drift). Record in Progress Log.
3. Idempotence check: second --stage all run must be fast (gates hit) and verifier still PASS.

## STEP 7 — Notebook verification [x]
No nbconvert in env (verified ModuleNotFoundError). Use cell-exec harness (in snapshot folder, not repo): loads .ipynb, execs each code cell in one shared namespace with cwd=repo, captures stdout per cell.
- Mode A (artifacts present): all cells complete; stdout + display payloads compare vs snapshot extracts (HTML tables byte-compare after whitespace normalization; cell 11 Image path per D4).
- Mode B (artifacts absent): move artifacts aside, exec cells 4..21 from scratch (each stage computes; ~18 min), verifier PASS again.
- Recommended order: Step 6 CLI -> verify -> Mode A -> Mode B if time. Record which modes ran in Progress Log. Manual VSCode/Jupyter Run-All is an acceptable substitute — record it.

## STEP 8 — Cleanup and final report [x]
- git status review: deleted evaluation.py/model.py/memory.py; modified pyproject. Commit in logical chunks (suggested: hints+dead code / consolidation / stages+CLI / notebook) — confirm with user before committing if not already instructed.
- Final report: line counts before/after (src total was 3330 lines: ann 304, cv 432, data 193, evaluation 280, memory 16, model 45, paths 38, plots 246, random_forest 59, repeated_cv 1048, shap 407, ui 198, xgboost 62), verifier output, notebook mode results, any equivalence exceptions.

## Out of scope
- datasets/MASTER-PCI-ML26.xlsx (unused; leave).
- catatan/*.md content (except adding this plan per Step 0).
- Any change to seeds, search spaces, CV splitter algorithm, model hyperparameter defaults, plot styling, or notebook markdown layout beyond D5 cell-22 rows.
- CUDA/GPU paths, new dependencies, test suite (verifier script is the safety net).

## Progress Log
- 2026-12-06 — Plan approved (D1-D9 defaults). Plan written to .opencode/plan (Plan-mode restriction); implementation to move it to catatan/ at Step 0. Next action: Step 0/1 after switching out of Plan mode.
- 2026-12-06 — Step 0 done: plan moved to catatan/pci-ml-refactoring-plan.md (this file is now canonical).
- 2026-12-06 — Step 1 done: snapshot at C:/Users/Naim/Desktop/pci-ml-baseline (manifest.sha256, 64 entries; 39 notebook output extracts in notebook_baseline/). Verifier verify.py passes snapshot vs original repo (FAILURES 0, exit 0), including RF/XGB/ANN model-prediction checks through current loaders. folds anomaly explained: per-model folds.csv files have doubled line endings (write_text of to_csv string on Windows); parsed content identical to root folds.csv (verifier folds check PASS).
- 2026-12-06 — Step 2 done: stripped all type hints in cv.py and repeated_cv.py (from __future__ annotations, typing Iterable/Sequence, parameter/return annotations); removed unused imports (shutil, Iterable); deleted dead legacy: model.py make_folds/fold_mae_se/rank_models, plots.py plot_cv_oof, ui.py model_comparison_table/model_selection_summary/show_model_comparison/show_repeated_cv_comparison, evaluation.py cv_metrics/save_eval_inputs/save_cv_predictions/save_cv_outputs/load_eval/cv_predictions_path, repeated_cv.py save_fold_artifacts/assemble_model. DEVIATION: resolve_model_info reuse branch (eval_path/load_eval based) removed at the Step 2/3 boundary, tune-only now, required to dissolve evaluation.py at Step 3; the baseline live path was tune-stratified and the verifier still passes. The --mode CLI arg is retained (now inert) until Step 4 removes it. pyproject: single script pci-ml = pci_ml.repeated_cv:main (D6).
- 2026-12-06 — Step 3 done: paths.py is sole path owner (smoke= parameter retained on repeated_cv path helpers until Step 4, per step boundary). score_prediction + mean_fold_mae absorbed into cv.py; model.py and evaluation.py DELETED. save_test_predictions, read_json, write_json (plain dump; replaced write_json_atomic at 7 call sites), load_repeated_cv_summary/load_repeated_cv_model_summary now live in repeated_cv.py. ann.py/random_forest.py/xgboost.py path functions delegate to paths.model_path; duplicated ROOT_DIR/models_dir/tag definitions removed. Notebook: minimal patch only — cell 4 import redirected from pci_ml.evaluation to pci_ml.repeated_cv (full cell rewrite remains Step 5); notebook JSON valid, 23 cells. Verification: all-module import OK; python -m pci_ml.repeated_cv --stage split exit 0; load_rf/load_xgb predictions maxdiff 0.0 vs baseline test predictions; verifier FAILURES 0; git diff 12 files, +167/-740. STOP POINT per user instruction (implement up until step 3): Steps 4-8 NOT started. Next action: Step 4 (stage rewrite of repeated_cv.py) when resumed.
- 2026-12-06 — Step 4 done: repeated_cv.py rewritten as shared stage module + CLI (ensure_split/load_split/run_model_stage/compare_stage/shap_stage; --stage split|models|shap|all; --mode/--smoke/--log-level deleted; logging-to-file deleted, plain prints; smoke= param removed from paths helpers). data.py: load_data read_excel only (D8), prepare_data added, ModelInput deleted. ann.py: fit_ann requires validation arrays, train_ann degenerate group split now raises, save_ann features required + slim checkpoint (model_params/training_params/feature_names/seed/state_dict), load_ann direct indexing, gc.collect removed, ann_param_table wrapper deleted. random_forest/xgboost: shared make_rf/make_xgb constructors used by tuning and fit_predict; param_table wrappers deleted. ui.py: param_table collapsed to one layer (HTML verified byte-identical vs baseline notebook extracts), repeated_cv display builders use direct indexing, df_preview None guard removed. shap.py: DeepExplainer only (KernelExplainer fallback + dead branch removed), resolve_model strict, _normalise_values list-unwrap removed. cv.py: compute_wins pure (returns dict, no mutation), rank_models_repeated computes wins internally, stable_hash deleted. memory.py DELETED (D3). NOTE on wins: per-model summary writes aggregate.wins=0/top-level wins=0; compare_stage injects true wins and rewrites per-model summaries (docs in Step 4 design) so cached-mode notebook metric lines match baseline. Verification: gate tests read-only hits for rf/xgb/ann (test MAE 3.952/2.905/3.105), pure ranking xgb>ann>rf se=0.0566 wins 0/9/1, shap_stage cache hit (XGBoost TreeExplainer, 238 rows), tiny RF/XGB/ANN candidate smokes finite, ANN save/load roundtrip maxdiff 0.0 with exactly the 5 new checkpoint keys, CLI --stage split exit 0, baseline verifier FAILURES 0.
- 2026-12-06 — Step 5 done: notebook code cells 4,6,9,11,13,15,17,19,21 rewritten onto stage functions (RUN_CV_IN_NOTEBOOK and all release() calls gone); cell 11 cached figure via Image (D4); per-model cells use run_model_stage gate + param_table from summary.json (list-form params preserved, HTML verified byte-identical for rf/xgb/ann param tables and the comparison table); cell 19 uses compare_stage; cell 21 uses shap_stage with existing display calls. Markdown: all cells byte-identical to HEAD except cell 22 (D5 row edits/deletions only) — verified programmatically against git HEAD. Edited code cells have outputs cleared (execution_count null) pending Step 7 re-execution. Initial cell-template placeholder bug in cells 13/15/17 was caught by compile validation and fixed before finishing. Steps 6-8 NOT started. Next action: Step 6 (clean-room rerun + verifier; note verifier must be updated for the new top-summary schema keys — format_version/config_hash/status removed there — before trusting its FAIL/PASS on the regenerated artifacts).
- 2026-12-06 — Step 6 done: clean-room CLI rerun (--stage all from raw xlsx, artifacts moved to snapshot) EXIT 0 in 16:42, printed metrics identical to baseline (rf 5.941/3.952, xgb 4.399/2.905, ann 5.084/3.105). Verifier schema updates required and applied (snapshot folder, not repo): exclude status + final_fit_seconds (timing), skip top-level wins (baseline top-level wins was stale 0 written pre-compute_wins; new compare_stage writes correct 9/1, aggregate.wins checked and PASS), folds.csv path basename-normalized (D7), figure 06 dimension tolerance 16px (Agg vs inline tight-bbox). After these, only figures 01/06 failed (notebook-generated, created in Step 7); ALL numeric artifacts PASS (split, OOFx30, repeats, summaries, tuned params, test predictions, SHAP, folds, model predictions via new loaders). Idempotence: second --stage all EXIT 0 in 14.6s, verifier unchanged.
- 2026-12-06 — Step 7 done: notebook executed via cell-exec harness (snapshot exec_notebook.py; nbconvert unavailable; cell 1 autoreload skipped in harness only). Mode A (artifacts present): initially cell 9 stdout duplicated the split line — ensure_split printed internally AND returned summary for the cell to print. FIXED in repeated_cv.py (print moved to callers: notebook cell / CLI main). After fix: all cells stdout PASS vs baseline extracts, exit 0. UI HTML byte-identical checks from Step 5 also PASS. Mode B (artifacts absent, fresh): first run completed all cells; cells 13/15/17 stdout differ only by stage progress prints preceding the baseline display lines (verified tails after filtering harness display reprs); BUT ANN tuning_best_mae drifted 4.4263 vs baseline 4.4444 (diff 0.018) with IDENTICAL best_params — cause: notebook harness default torch threads vs CLI threads=1. FIXED: torch.set_num_threads(1) inside run_model_stage (ANN determinism CLI==notebook). Mode B rerun: harness exit 0 (cell 9 fresh-split and cells 13/15/17 progress diffs are the documented expected diffs), verifier FULL PASS (FAILURES 0) on notebook-generated artifacts. Figure 06 dims Agg-harness 1635x1183 vs baseline Jupyter 1631x1175 (4x8px tight-bbox backend difference, same data/code).
- 2026-12-06 — Step 8 done (except commit, gated): no stray files in repo (tmp-smoke scratch removed/verified absent); __pycache__ gitignored; old logs/ untouched (now unused by code). Final src LOC: ann 281, cv 436, data 159, paths 90, plots 147, random_forest 55, repeated_cv 653, shap 390, ui 137, xgboost 57, __init__ 0 (total 2405 vs 3330 baseline). git diff overall: 30 files, +630/-2893 (includes regenerated artifacts; per-model folds.csv/state.json/config.json deletions per D7/no-resume design). NOT committed: per plan Step 8 gate, commit only after user confirmation. Suggested chunks: (1) hints+dead code+consolidation (Steps 2-3), (2) stage rewrite+notebook (Steps 4-5 + thread fix), (3) regenerated artifacts (Steps 6-7), (4) this plan file (git add -f, gitignore *.md rule). Branch at implementation time: stratified-cv-nemo at 35c52e2, all changes in working tree.
