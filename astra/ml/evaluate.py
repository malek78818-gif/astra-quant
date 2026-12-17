"""Walk-forward model evaluation: tune and calibrate inside each training window, predict the following test
block, and compare every model with simple baselines on the out-of-sample predictions only."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error, roc_auc_score

from astra.core.errors import InsufficientDataError
from astra.ml.calibration import Calibrator, expected_calibration_error
from astra.ml.cv import PurgedWalkForward
from astra.ml.models import SEARCH_SPACES, BaseRate, Task, TrainMean, build, set_search_params
from astra.research.result import newey_west_se


@dataclass
class MLReport:
    task: Task
    target: str
    horizon: int
    data_source: str
    features: list[str]
    predictions: pd.DataFrame  # OOS rows: index (symbol, session_date); y and one column per model
    metrics: pd.DataFrame  # one row per model
    fold_metrics: pd.DataFrame
    chosen_params: pd.DataFrame
    comparisons: pd.DataFrame  # Diebold-Mariano style tests against the baseline
    importance: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _split_validation(dates: pd.Series, label_end: pd.Series, frac: float) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(dates.to_numpy())
    cut = uniq[int(len(uniq) * (1 - frac))]
    fit = np.nonzero((dates.to_numpy() < cut) & (label_end.to_numpy() < cut))[0]
    val = np.nonzero(dates.to_numpy() >= cut)[0]
    return fit, val


def _loss(task: Task, y: np.ndarray, p: np.ndarray) -> float:
    if task == "classification":
        return float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))
    return float(np.mean((y - p) ** 2))


def _predict(task: Task, model: Any, x: pd.DataFrame) -> np.ndarray:
    out: np.ndarray = np.asarray(
        model.predict_proba(x)[:, 1] if task == "classification" else model.predict(x), dtype=float)
    return out


def _row_losses(task: Task, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    if task == "classification":
        p = np.clip(p, 1e-6, 1 - 1e-6)
        ll: np.ndarray = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        return ll
    sq: np.ndarray = (y - p) ** 2
    return sq


def _metrics(task: Task, y: np.ndarray, p: np.ndarray, dates: pd.Series | None = None) -> dict[str, float]:
    if task == "classification":
        out = {"log_loss": _loss(task, y, p), "brier": float(brier_score_loss(y, p)),
               "accuracy": float(accuracy_score(y, p > 0.5)), "ece": expected_calibration_error(p, y)}
        out["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
        return out
    out = {"rmse": float(np.sqrt(np.mean((y - p) ** 2))), "mae": float(mean_absolute_error(y, p))}
    if dates is not None:
        df = pd.DataFrame({"d": dates.to_numpy(), "y": y, "p": p})
        ic = df.groupby("d").apply(lambda g: g["y"].corr(g["p"], method="spearman") if len(g) > 4 else np.nan,
                                   include_groups=False).dropna()
        out["ic_mean"] = float(ic.mean()) if len(ic) else float("nan")
        out["ic_t"] = float(ic.mean() / newey_west_se(ic.to_numpy(), 5)) if len(ic) > 10 else float("nan")
    return out


def walk_forward_ml(x: pd.DataFrame, y: pd.Series, label_end: pd.Series, *, task: Task, data_source: str,
                    models: tuple[str, ...] = ("logistic", "random_forest", "gbm", "xgboost"), horizon: int = 1,
                    cv: PurgedWalkForward | None = None, tune: bool = True, calibrate: bool = True,
                    validation_frac: float = 0.2, importance_repeats: int = 3, seed: int = 0) -> MLReport:
    """``x`` is indexed (symbol, session_date) with features known at the close of session_date; ``y`` and
    ``label_end`` share the index."""
    df = x.join(y.rename("__y__")).join(label_end.rename("__end__"))
    df = df[df["__y__"].notna() & df["__end__"].notna()]
    df = df.sort_index(level="session_date", kind="stable")
    dates = pd.Series(df.index.get_level_values("session_date"), index=df.index)
    feats = list(x.columns)
    cv = cv or PurgedWalkForward()
    preds: list[pd.DataFrame] = []
    fold_rows, chosen_rows = [], []
    imp_rows: list[dict[str, Any]] = []
    warns: list[str] = []
    folds = list(cv.split(dates, df["__end__"]))
    if not folds:
        raise InsufficientDataError("not enough sessions for one walk-forward fold")
    base_name = "base_rate" if task == "classification" else "train_mean"
    for k, fold in enumerate(folds):
        tr, te = df.iloc[fold.train], df.iloc[fold.test]
        if len(tr) < 200 or len(te) == 0:
            continue
        fit_idx, val_idx = _split_validation(dates.iloc[fold.train], tr["__end__"], validation_frac)
        fit_part, val_part = tr.iloc[fit_idx], tr.iloc[val_idx]
        out = pd.DataFrame({"y": te["__y__"].to_numpy()}, index=te.index)
        base = (BaseRate() if task == "classification" else TrainMean()).fit(tr[feats], tr["__y__"].to_numpy())
        out[base_name] = _predict(task, base, te[feats])
        if task == "regression":
            out["zero"] = 0.0
        for name in models:
            space = SEARCH_SPACES.get(name, {}) if tune else {}
            combos = [dict(zip(space, v, strict=True)) for v in itertools.product(*space.values())] or [{}]
            best, best_loss = combos[0], np.inf
            if len(combos) > 1:
                for c in combos:
                    m = set_search_params(build(name, task, seed=seed), c).fit(fit_part[feats], fit_part["__y__"])
                    loss = _loss(task, val_part["__y__"].to_numpy(), _predict(task, m, val_part[feats]))
                    if loss < best_loss:
                        best, best_loss = c, loss
            chosen_rows.append({"fold": k, "model": name, **{f"param_{a}": b for a, b in best.items()}})
            model = set_search_params(build(name, task, seed=seed), best)
            if task == "classification" and calibrate:
                model.fit(fit_part[feats], fit_part["__y__"])
                cal = Calibrator().fit(_predict(task, model, val_part[feats]), val_part["__y__"].to_numpy())
                p = cal.transform(_predict(task, model, te[feats]))
            else:
                model.fit(tr[feats], tr["__y__"])
                p = _predict(task, model, te[feats])
            out[name] = p
            if k == len(folds) - 1 and importance_repeats > 0:
                scoring = "neg_log_loss" if task == "classification" else "neg_mean_squared_error"
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pi = permutation_importance(model, te[feats], te["__y__"], scoring=scoring,
                                                n_repeats=importance_repeats, random_state=seed)
                for f, mu, sd in zip(feats, pi.importances_mean, pi.importances_std, strict=True):
                    imp_rows.append({"model": name, "feature": f, "importance": float(mu), "std": float(sd)})
        if len(models) > 1:
            out["ensemble"] = out[list(models)].mean(axis=1)
        for col in out.columns.drop("y"):
            fold_rows.append({"fold": k, "model": col, "test_start": fold.test_start.date(),
                              "test_end": fold.test_end.date(), "n_train": len(tr), "purged": fold.purged,
                              **_metrics(task, out["y"].to_numpy(), out[col].to_numpy())})
        preds.append(out)
    if not preds:
        raise InsufficientDataError("every fold had too little training data")
    allp = pd.concat(preds)
    d_all = pd.Series(allp.index.get_level_values("session_date"))
    model_cols = [c for c in allp.columns if c != "y"]
    mrows = [{"model": c, "n_obs": len(allp), **_metrics(task, allp["y"].to_numpy(), allp[c].to_numpy(), d_all)}
             for c in model_cols]
    metrics = pd.DataFrame(mrows).set_index("model")
    comp_rows = []
    base_loss = _row_losses(task, allp["y"].to_numpy(), allp[base_name].to_numpy())
    for col in model_cols:
        if col == base_name:
            continue
        diff = pd.Series(_row_losses(task, allp["y"].to_numpy(), allp[col].to_numpy()) - base_loss)
        per_date = pd.Series(diff.to_numpy(dtype=float)).groupby(d_all.to_numpy()).mean().astype(float)
        se = newey_west_se(per_date.to_numpy(), max(horizon - 1, 1))
        t = float(per_date.mean() / se) if se > 0 else float("nan")
        comp_rows.append({"model": col, "baseline": base_name, "mean_loss_diff": float(per_date.mean()), "t": t,
                          "p_value_better": float(stats.norm.cdf(t)) if np.isfinite(t) else float("nan"),
                          "n_dates": len(per_date)})
    comps = pd.DataFrame(comp_rows)
    if not comps.empty and not (comps["p_value_better"] < 0.05).any():
        warns.append("No model beat the baseline at the 5% level out of sample")
    return MLReport(task=task, target=str(y.name), horizon=horizon, data_source=data_source, features=feats,
                    predictions=allp, metrics=metrics, fold_metrics=pd.DataFrame(fold_rows),
                    chosen_params=pd.DataFrame(chosen_rows), comparisons=comps,
                    importance=pd.DataFrame(imp_rows), warnings=warns)
