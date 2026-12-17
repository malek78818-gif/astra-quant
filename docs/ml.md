# Machine-learning engine (M9)

## Targets (`forward_targets`)

A decision after the close of session t can trade at the next open at the earliest, so every target runs from
the open of t+1 to the close of t+h (h = 5, 20, 60 by default):

| Target | Definition |
| --- | --- |
| `fwd_ret_h` | close(t+h) / open(t+1) - 1, total-return adjusted |
| `up_h` | `fwd_ret_h > 0` (probability of a positive return) |
| `exceed_h` | `fwd_ret_h > threshold` (default 2%) |
| `fwd_vol_h` | annualised standard deviation of daily log returns over t+1..t+h |
| `adverse_h` | the lowest low over t+1..t+h is at least `adverse` (default 5%) below the entry open |

`label_end_h` records the last session each label uses. Rows without enough future data get no label.

## Validation (`PurgedWalkForward`, `walk_forward_ml`)

- Test blocks follow an initial training period; training is expanding or rolling.
- Training rows whose label ends on or after the test start are purged; an optional embargo drops more sessions.
- Inside each training window the last 20% of sessions is a validation slice (itself purged). Hyperparameters
  are chosen on it from small grids (`SEARCH_SPACES`); for classifiers, isotonic calibration is fitted on it.
- Models: logistic (or ridge), random forest, histogram gradient boosting, XGBoost, and an equal-weight
  ensemble. Baselines: the training event rate (classification), the training mean and zero (regression).
- Out-of-sample metrics: log loss, Brier, accuracy, AUC and expected calibration error; RMSE, MAE and the
  daily Spearman information coefficient with a Newey-West t-statistic.
- Each model is compared with the baseline using per-date loss differences and Newey-West errors
  (horizon - 1 lags), a Diebold-Mariano style test. If none wins at 5%, the report says so.
- Permutation importance is computed on the last test block.

## Registry

`register_model` stores the artifact (joblib) and a row in `research.model_version` (migration 0002) with the
target, horizon, parameters, feature list and hash, training window, data source or snapshot, out-of-sample
metrics, code version and status (`candidate`, `approved`, `retired`). `load_model` refuses an artifact whose
SHA-256 or feature list does not match the registry.
