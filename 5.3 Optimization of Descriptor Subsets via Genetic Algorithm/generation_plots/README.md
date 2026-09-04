# Generation plots

- Run `Generation_Plots_From_GA_Logs.ipynb` after `../Optimization_of_Chemprompt.ipynb`.
- The notebook discovers `../evolutionary_process/**/best_each_generation.csv` and the newest completed `best_overall_metrics.csv` for each dataset, split, fold, and downstream model.
- The newest completed final flags are written to the repository-level `ga_selected_descriptor_flags.csv`. Existing valid rows are retained when a run is missing.
- Set `DATASETS`, `SPLIT_METHODS`, and `FOLDS` to select the plots to generate.
- Set `RANGE_SOURCES` to one or more of `validation`, `test`, and `train`:
  - `['validation', 'test']` gives validation and test plots a shared y-axis range.
  - `['validation']` or `['test']` computes the range from only that source.
- Optional test/train curves are read from `generation_fold_metrics_test.csv` and `generation_fold_metrics_train.csv` when those files exist.
