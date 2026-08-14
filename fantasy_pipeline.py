import re
import os
import pickle
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

# ML imports
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder

# Optional
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

# ------------------------
# Utilities
# ------------------------

def extract_first_number(cell) -> Optional[float]:
    """
    Extract first numeric token from cell. Works with:
      - numeric types (returns float)
      - strings like '157.54 All 2018 Games'
      - list-like strings "['9', '4']" -> returns 9
      - returns np.nan if nothing numeric
    """
    try:
        if cell is None:
            return np.nan
        if isinstance(cell, (int, float, np.integer, np.floating)):
            return float(cell)
        s = str(cell).strip()
        if s == "" or s.lower() in ("nan", "none"):
            return np.nan
        # handle list-like strings
        if s.startswith('[') and ']' in s:
            # take first comma-separated token
            s = s.strip("[]'\" ")
            s = s.split(',')[0]
        # remove commas inside numbers
        s = s.replace(",", "")
        m = re.search(r'([\-]?\d+\.?\d*)', s)
        return float(m.group(1)) if m else np.nan
    except Exception:
        return np.nan

def make_unique_columns(cols: List[str]) -> List[str]:
    """Append suffixes to duplicate column names to make them unique."""
    seen = {}
    out = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    return out

def detect_header_row(raw: pd.DataFrame, max_row_search: int = 8) -> int:
    """
    Find the header row index by looking for common column keywords.
    Returns 0 if none found within max_row_search rows.
    """
    keywords = ('year','date','fant','fantpt','games','g#','rk','tm','team','opp')
    max_r = min(max_row_search, raw.shape[0])
    for i in range(max_r):
        row = raw.iloc[i].astype(str).str.lower().tolist()
        if any(any(k in cell for k in keywords) for cell in row):
            return i
    return 0

# ------------------------
# Loading & cleaning
# ------------------------

def load_player_sheet(path: str, sheet_name=0) -> pd.DataFrame:
    """
    Load sheet flexibly: detect multi-row header, forward-fill header cells,
    make unique column names, return raw DataFrame starting after header.
    """
    raw = pd.read_excel(path, sheet_name=sheet_name, header=None, engine="openpyxl")
    hdr_row = detect_header_row(raw)
    header = raw.iloc[hdr_row].fillna(method='ffill').astype(str).tolist()
    header = [h.strip() if isinstance(h, str) else str(h) for h in header]
    header = make_unique_columns(header)
    data = raw.drop(index=range(hdr_row+1)).reset_index(drop=True)
    data.columns = header
    return data

def numericize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    For every column in df, create a numeric companion column with suffix '_num'
    that contains extract_first_number(cell).
    Returns original columns preserved plus numeric companions.
    Uses pd.concat once to avoid fragmentation warnings.
    """
    numeric_cols = {}
    for col in df.columns:
        numeric_cols[col + "_num"] = df[col].map(extract_first_number)
    numdf = pd.DataFrame(numeric_cols, index=df.index)
    out = pd.concat([df.reset_index(drop=True), numdf.reset_index(drop=True)], axis=1)
    return out

def detect_fantasy_column(df: pd.DataFrame) -> str:
    """
    Find fantasy points column name heuristically (prefers numeric companion).
    Returns the numeric column name (i.e. endswith '_num') to use as target.
    """
    # search for columns containing 'fant' or 'fpt' or 'fd'
    candidates = [c for c in df.columns if 'fant' in c.lower() or 'fpt' in c.lower() or 'fdpt' in c.lower() or c.lower().startswith('fd')]
    # return numeric companion if exists
    for c in candidates:
        if c.endswith('_num'):
            return c
        # if not numeric companion, try adding '_num'
        if (c + '_num') in df.columns:
            return c + '_num'
    # fallback: find any numeric column named like 'DK' or 'FDPt' etc.
    candidates2 = [c for c in df.columns if 'dk' in c.lower() or 'fd' in c.lower() or 'fpt' in c.lower()]
    for c in candidates2:
        if c.endswith('_num'):
            return c
        if (c + '_num') in df.columns:
            return c + '_num'
    # fallback: last numeric column
    num_cols = [c for c in df.columns if c.endswith('_num')]
    if not num_cols:
        raise ValueError("No numeric columns found in sheet; check the sheet formatting.")
    return num_cols[-1]

# ------------------------
# Preparing dataframe for modeling
# ------------------------

def prepare_cleaned_df(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Convert raw sheet to cleaned DataFrame:
      - drop completely empty columns
      - add numeric companions using numericize_frame
      - identify target fantasy column and rename it to 'FantPt'
      - keep common identity columns: Date, Year, Tm/Tm-like -> Team, Opp/Opponent-> Opp
    Returns cleaned_df, meta
    """
    df = raw_df.copy()
    df = df.dropna(axis=1, how='all')
    df = df.reset_index(drop=True)
    df_num = numericize_frame(df)
    # canonicalize team/opponent columns
    rename_map = {}
    for col in list(df_num.columns):
        if col.lower().strip() in ('tm','team','tm_0','team_0'):
            rename_map[col] = 'Team'
        if col.lower().strip() in ('opp','opponent','o','opp_0'):
            rename_map[col] = 'Opp'
        if col.lower().strip() in ('date','game date'):
            rename_map[col] = 'Date'
        if col.lower().strip() in ('year',):
            rename_map[col] = 'Year'
    if rename_map:
        df_num = df_num.rename(columns=rename_map)
    # detect fantasy numeric column
    try:
        fant_num_col = detect_fantasy_column(df_num)
    except ValueError as e:
        # Explanation and raise so user can fix sheet
        raise ValueError("Couldn't find a fantasy points numeric column automatically. "
                         "Ensure sheet contains a column like 'FantPt' or 'FDPt'.") from e
    # rename chosen fantasy numeric col to 'FantPt'
    df_num = df_num.rename(columns={fant_num_col: 'FantPt'})
    meta = {'fant_col': 'FantPt'}
    # Normalize Date/Year
    if 'Date' in df_num.columns:
        # coerce Date to datetime
        df_num['Date'] = pd.to_datetime(df_num['Date'], errors='coerce')
        if 'Year' not in df_num.columns or df_num['Year'].isna().all():
            df_num['Year'] = df_num['Date'].dt.year
    else:
        # if no Date, but Year exists numeric, ensure it's int
        if 'Year' in df_num.columns:
            df_num['Year'] = pd.to_numeric(df_num['Year'], errors='coerce').astype('Int64')
        else:
            # create synthetic Year as NaN; some model paths can still run with game-level inference
            df_num['Year'] = pd.NA
    # ensure Team and Opp exist as string columns (if not present create placeholders)
    if 'Team' not in df_num.columns:
        df_num['Team'] = df_num.apply(lambda r: '', axis=1)
    if 'Opp' not in df_num.columns:
        df_num['Opp'] = df_num.apply(lambda r: '', axis=1)
    # Move key columns to left for readability: Year, Date, Team, Opp, FantPt
    cols = list(df_num.columns)
    preferred = [c for c in ['Year','Date','Team','Opp','FantPt'] if c in cols]
    other = [c for c in cols if c not in preferred]
    df_num = df_num[preferred + other]
    return df_num, meta

# ------------------------
# Feature engineering
# ------------------------

def build_time_features(df: pd.DataFrame, rolling_windows: List[int] = [1,3,5]) -> pd.DataFrame:
    """
    Build lag and rolling features. Detect whether sheet is game-level or season-level:
     - If 'Date' exists and many rows => treat as game-level (rolling per-game windows)
     - Else treat as season-level (lag per season rows)
    Adds:
     - for each numeric column ending with '_num' except 'FantPt', create lag1, lag2 and rolling mean columns
     - lagged Fantasy columns Fant_lag1, Fant_lag2, Fant_roll2
    Returns df with new columns appended (uses single pd.concat to avoid fragmentation)
    """
    out = df.copy().reset_index(drop=True)
    # determine game-level
    is_game_level = ('Date' in out.columns and out['Date'].notna().any() and out.shape[0] > 25)
    # identify numeric columns to create features from
    numeric_cols = [c for c in out.columns if c.endswith('_num') and c != 'FantPt']
    newcols = {}
    if is_game_level:
        # sort by Date
        try:
            out = out.sort_values('Date').reset_index(drop=True)
        except Exception:
            out = out.reset_index(drop=True)
        for c in numeric_cols:
            # create lag1
            newcols[f"{c}_lag1"] = out[c].shift(1)
            # rolling windows
            for w in rolling_windows:
                newcols[f"{c}_roll{w}"] = out[c].rolling(window=w, min_periods=1).mean().shift(1)
    else:
        # season-level: sort by Year if present
        if 'Year' in out.columns and out['Year'].notna().any():
            out = out.sort_values('Year').reset_index(drop=True)
        for c in numeric_cols:
            newcols[f"{c}_lag1"] = out[c].shift(1)
            newcols[f"{c}_lag2"] = out[c].shift(2)
            newcols[f"{c}_roll2"] = out[c].shift(1).rolling(window=2, min_periods=1).mean()
    # lag Fantasy
    newcols['Fant_lag1'] = out['FantPt'].shift(1)
    newcols['Fant_lag2'] = out['FantPt'].shift(2)
    newcols['Fant_roll2'] = out['FantPt'].shift(1).rolling(window=2, min_periods=1).mean()
    newdf = pd.DataFrame(newcols, index=out.index)
    out = pd.concat([out, newdf], axis=1)
    return out

# ------------------------
# Model helpers
# ------------------------

def expanding_backtest_predict(model, X: pd.DataFrame, y: pd.Series, n_splits:int = 5) -> np.ndarray:
    """
    Walk-forward expanding window backtest.
    Returns array of OOS predictions aligned to y (NaN for initial training region).
    """
    n = len(X)
    if n < 3:
        # Not enough rows to backtest; return all-NaN preds
        return np.full(len(y), np.nan)
    n_splits = min(n_splits, max(2, n-1))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    preds = np.full(shape=len(y), fill_value=np.nan)
    for train_idx, test_idx in tscv.split(X):
        Xtr, ytr = X.iloc[train_idx], y.iloc[train_idx]
        Xte = X.iloc[test_idx]
        # fit fresh model on training window
        m = model
        m.fit(Xtr, ytr)
        preds[test_idx] = m.predict(Xte)
    return preds

def evaluate_preds(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    mask = ~np.isnan(y_pred)
    if mask.sum() == 0:
        return {'mae': np.nan, 'rmse': np.nan, 'spearman': np.nan, 'n': 0}
    y_true_ok = y_true.iloc[mask]
    y_pred_ok = y_pred[mask]
    mae = mean_absolute_error(y_true_ok, y_pred_ok)
    rmse = mean_squared_error(y_true_ok, y_pred_ok, squared=False)
    try:
        from scipy.stats import spearmanr
        sp = spearmanr(y_true_ok, y_pred_ok).correlation
    except Exception:
        sp = np.nan
    return {'mae': float(mae), 'rmse': float(rmse), 'spearman': float(sp) if sp is not None else np.nan, 'n': int(mask.sum())}

# ------------------------
# Main pipeline
# ------------------------

def run_pipeline(filepath: str, sheet: str='Lamar', out_dir: str='results', use_xgb: bool=True):
    print("Pipeline start. Loading:", filepath, "sheet:", sheet)
    outdir = Path(out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load
    raw = load_player_sheet(filepath, sheet_name=sheet)
    print("Raw sheet loaded. shape:", raw.shape)
    cleaned, meta = prepare_cleaned_df(raw)
    print("Cleaned shape:", cleaned.shape)
    # Build time features
    fe = build_time_features(cleaned)
    print("Features built. columns:", len(fe.columns))

    # Determine modeling matrix
    # Drop string identifier columns except leave Year/Date/Team/Opp for metadata
    id_cols = [c for c in fe.columns if not c.endswith('_num') and c in ('Year','Date','Team','Opp')]
    # all features: numeric columns and engineered columns; exclude raw string columns and FantPt itself
    candidate_feature_cols = [c for c in fe.columns if ( (c.endswith('_num') or any(s in c for s in ['_lag','_roll'])) and c != 'FantPt')]
    # ensure Fant_lag1 included if present
    if 'Fant_lag1' in fe.columns and 'Fant_lag1' not in candidate_feature_cols:
        candidate_feature_cols = ['Fant_lag1'] + candidate_feature_cols

    X_all = fe[candidate_feature_cols].fillna(0)
    y_all = fe['FantPt'].astype(float).fillna(0)

    print(f"Using {len(candidate_feature_cols)} features for modeling (sample):", candidate_feature_cols[:12])

    results = {}
    # Ridge baseline
    ridge = RidgeCV(alphas=np.logspace(-3,3,11), cv=TimeSeriesSplit(n_splits=min(5,max(2,len(X_all)-1))))
    preds_ridge = expanding_backtest_predict(ridge, X_all, y_all, n_splits=min(5,max(2,len(X_all)-1)))
    results['ridge'] = {'preds': preds_ridge, 'model': ridge, 'metrics': evaluate_preds(y_all, preds_ridge)}

    # Random Forest
    rf = RandomForestRegressor(n_estimators=400, random_state=42)
    preds_rf = expanding_backtest_predict(rf, X_all, y_all, n_splits=min(5,max(2,len(X_all)-1)))
    results['rf'] = {'preds': preds_rf, 'model': rf, 'metrics': evaluate_preds(y_all, preds_rf)}

    # XGBoost optional
    if use_xgb and XGB_AVAILABLE:
        xg = xgb.XGBRegressor(n_estimators=400, random_state=42, objective='reg:squarederror')
        preds_xg = expanding_backtest_predict(xg, X_all, y_all, n_splits=min(5,max(2,len(X_all)-1)))
        results['xg'] = {'preds': preds_xg, 'model': xg, 'metrics': evaluate_preds(y_all, preds_xg)}
    else:
        if use_xgb and not XGB_AVAILABLE:
            print("XGBoost requested but not installed; skipping.")

    # Ensemble (average available model predictions by column-wise mean ignoring NaN)
    model_preds_stack = np.vstack([results[k]['preds'] for k in results.keys() if results[k]['preds'] is not None])
    if model_preds_stack.shape[0] == 0:
        ensemble_preds = np.full(len(y_all), np.nan)
    else:
        ensemble_preds = np.nanmean(model_preds_stack, axis=0)
    results['ensemble'] = {'preds': ensemble_preds, 'metrics': evaluate_preds(y_all, ensemble_preds)}

    # Save backtest preds aligned with metadata
    preds_df = fe[[c for c in ['Year','Date','Team','Opp'] if c in fe.columns]].copy()
    for k in results:
        preds_df[f'pred_{k}'] = results[k]['preds']

    # Summary metrics
    metrics = []
    for k in results:
        m = results[k]['metrics']
        metrics.append({'model': k, 'mae': m['mae'], 'rmse': m['rmse'], 'spearman': m['spearman'], 'n': m['n']})
    metrics_df = pd.DataFrame(metrics)

    # Feature importances for RF (if trained) and Ridge coefficients
    feat_imp_df = pd.DataFrame()
    if 'rf' in results:
        try:
            rf_model = results['rf']['model']
            # fit on full data for final model
            rf_model.fit(X_all, y_all)
            rf_imp = getattr(rf_model, 'feature_importances_', None)
            if rf_imp is not None:
                feat_imp_df = pd.DataFrame({'feature': X_all.columns, 'importance': rf_imp}).sort_values('importance', ascending=False)
        except Exception as e:
            print("Could not compute RF feature importances:", e)
    if 'ridge' in results:
        try:
            ridge_final = results['ridge']['model']
            ridge_final.fit(X_all, y_all)
            # coefficients
            coef = ridge_final.coef_
            ridge_df = pd.DataFrame({'feature': X_all.columns, 'coef': coef}).sort_values('coef', key=lambda s: s.abs(), ascending=False)
        except Exception as e:
            print("Could not compute Ridge coefficients:", e)
            ridge_df = pd.DataFrame()

    # Save models (final fit on entire data)
    final_models = {}
    # Fit each model to full training set for future predictions
    for key in ('ridge','rf','xg'):
        if key in results:
            m = results[key]['model']
            try:
                m.fit(X_all, y_all)
                final_models[key] = m
                with open(outdir / f"model_{key}.pkl", "wb") as f:
                    pickle.dump(m, f)
            except Exception as e:
                print(f"Could not fit/save final model {key}:", e)

    # Save outputs to Excel
    out_xlsx = outdir / f"{Path(filepath).stem}_{sheet}_results.xlsx"
    with pd.ExcelWriter(out_xlsx) as w:
        fe.to_excel(w, sheet_name="features_full", index=False)
        preds_df.to_excel(w, sheet_name="backtest_predictions", index=False)
        metrics_df.to_excel(w, sheet_name="metrics", index=False)
        if not feat_imp_df.empty:
            feat_imp_df.to_excel(w, sheet_name="rf_feature_importances", index=False)
        if 'ridge_df' in locals() and not ridge_df.empty:
            ridge_df.to_excel(w, sheet_name="ridge_coefs", index=False)
    print("Saved results to:", out_xlsx)

    # Print summary
    print("Model metrics:")
    print(metrics_df.to_string(index=False))
    print("Pipeline complete.")
    return {'fe': fe, 'preds_df': preds_df, 'metrics_df': metrics_df, 'models': final_models}

# ------------------------
# CLI
# ------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fantasy points pipeline for a player sheet")
    parser.add_argument("--file", "-f", required=True, help="Path to Excel workbook containing player sheets")
    parser.add_argument("--sheet", "-s", default="Lamar", help="Sheet name to process (default: Lamar)")
    parser.add_argument("--out", "-o", default="results", help="Output directory (default: results)")
    parser.add_argument("--no_xgb", action="store_true", help="Disable XGBoost even if installed")
    args = parser.parse_args()

    run_pipeline(args.file, sheet=args.sheet, out_dir=args.out, use_xgb=not args.no_xgb)