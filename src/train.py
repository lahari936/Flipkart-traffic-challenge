import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from lightgbm import LGBMRegressor, early_stopping
from catboost import CatBoostRegressor
from src.utils import get_logger

logger = get_logger("train")

def run_time_split_validation(X_train, y_train, cat_cols, days):
    """
    Performs a clean temporal validation split:
    Train on Day 48, validate on Day 49.
    """
    logger.info("Starting Time-Split Validation (Train: Day 48, Val: Day 49)...")
    
    # Identify indices
    train_idx = np.where(days == 48)[0]
    val_idx = np.where(days == 49)[0]
    
    X_tr, y_tr = X_train.iloc[train_idx], y_train[train_idx]
    X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]
    
    # LightGBM
    lgb_model = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=63,
        random_state=42,
        verbose=-1
    )
    
    lgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[early_stopping(stopping_rounds=50, verbose=False)]
    )
    
    lgb_preds = lgb_model.predict(X_va)
    lgb_rmse = np.sqrt(mean_squared_error(y_va, lgb_preds))
    lgb_mae = mean_absolute_error(y_va, lgb_preds)
    logger.info(f"Time-Split - LightGBM: RMSE = {lgb_rmse:.6f}, MAE = {lgb_mae:.6f}")
    
    # CatBoost
    # For CatBoost, we exclude high-cardinality categorical columns to speed up training drastically
    cb_exclude = ['geohash', 'geohash_5', 'geohash_4']
    X_tr_cb = X_tr.drop(columns=cb_exclude).copy()
    X_va_cb = X_va.drop(columns=cb_exclude).copy()
    cb_cat_cols = [c for c in cat_cols if c not in cb_exclude]
    
    # Convert categorical columns to string for CatBoost
    for col in cb_cat_cols:
        X_tr_cb[col] = X_tr_cb[col].astype(str)
        X_va_cb[col] = X_va_cb[col].astype(str)
        
    cb_model = CatBoostRegressor(
        iterations=300,
        learning_rate=0.08,
        depth=6,
        random_seed=42,
        verbose=False,
        early_stopping_rounds=30
    )
    
    cb_model.fit(
        X_tr_cb, y_tr,
        cat_features=cb_cat_cols,
        eval_set=(X_va_cb, y_va)
    )
    
    cb_preds = cb_model.predict(X_va_cb)
    cb_rmse = np.sqrt(mean_squared_error(y_va, cb_preds))
    cb_mae = mean_absolute_error(y_va, cb_preds)
    logger.info(f"Time-Split - CatBoost: RMSE = {cb_rmse:.6f}, MAE = {cb_mae:.6f}")
    
    # Blend
    blend_preds = 0.5 * lgb_preds + 0.5 * cb_preds
    blend_rmse = np.sqrt(mean_squared_error(y_va, blend_preds))
    blend_mae = mean_absolute_error(y_va, blend_preds)
    logger.info(f"Time-Split - Ensemble Blend (50/50): RMSE = {blend_rmse:.6f}, MAE = {blend_mae:.6f}")
    
    return blend_rmse, blend_mae


def train_cv_pipeline(X_train, y_train, X_test, cat_cols, n_splits=5):
    """
    Performs robust 5-Fold Cross-Validation for LightGBM and CatBoost,
    computes out-of-fold (OOF) predictions, averages test predictions,
    and returns final ensemble predictions and metadata.
    """
    logger.info(f"Starting {n_splits}-Fold Cross Validation pipeline...")
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    oof_lgb = np.zeros(len(X_train))
    oof_cb = np.zeros(len(X_train))
    
    test_preds_lgb = np.zeros(len(X_test))
    test_preds_cb = np.zeros(len(X_test))
    
    lgb_importances = np.zeros(X_train.shape[1])
    
    # For CatBoost, exclude high-cardinality categories to train drastically faster
    cb_exclude = ['geohash', 'geohash_5', 'geohash_4']
    X_train_cb = X_train.drop(columns=cb_exclude).copy()
    X_test_cb = X_test.drop(columns=cb_exclude).copy()
    cb_cat_cols = [c for c in cat_cols if c not in cb_exclude]
    
    # Convert categorical columns to string for CatBoost
    for col in cb_cat_cols:
        X_train_cb[col] = X_train_cb[col].astype(str)
        X_test_cb[col] = X_test_cb[col].astype(str)
        
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        logger.info(f"--- Training Fold {fold + 1} ---")
        
        # Split features and target
        X_tr, y_tr = X_train.iloc[train_idx], y_train[train_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]
        
        # CatBoost split
        X_tr_cb, X_va_cb = X_train_cb.iloc[train_idx], X_train_cb.iloc[val_idx]
        
        # 1. Train LightGBM
        lgb = LGBMRegressor(
            n_estimators=1200,
            learning_rate=0.03,
            num_leaves=63,
            random_state=42 + fold,
            verbose=-1
        )
        lgb.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)]
        )
        
        oof_lgb[val_idx] = lgb.predict(X_va)
        test_preds_lgb += lgb.predict(X_test) / n_splits
        lgb_importances += lgb.feature_importances_ / n_splits
        
        # 2. Train CatBoost
        cb = CatBoostRegressor(
            iterations=350,
            learning_rate=0.08,
            depth=6,
            random_seed=42 + fold,
            verbose=False,
            early_stopping_rounds=30
        )
        cb.fit(
            X_tr_cb, y_tr,
            cat_features=cb_cat_cols,
            eval_set=(X_va_cb, y_va)
        )
        
        oof_cb[val_idx] = cb.predict(X_va_cb)
        test_preds_cb += cb.predict(X_test_cb) / n_splits
        
        # Fold scores
        fold_lgb_rmse = np.sqrt(mean_squared_error(y_va, oof_lgb[val_idx]))
        fold_cb_rmse = np.sqrt(mean_squared_error(y_va, oof_cb[val_idx]))
        logger.info(f"Fold {fold + 1} - LGBM RMSE: {fold_lgb_rmse:.6f} | CatBoost RMSE: {fold_cb_rmse:.6f}")
        
    # Evaluate OOF performance
    lgb_cv_rmse = np.sqrt(mean_squared_error(y_train, oof_lgb))
    lgb_cv_mae = mean_absolute_error(y_train, oof_lgb)
    
    cb_cv_rmse = np.sqrt(mean_squared_error(y_train, oof_cb))
    cb_cv_mae = mean_absolute_error(y_train, oof_cb)
    
    logger.info(f"\nOverall CV LightGBM: RMSE = {lgb_cv_rmse:.6f}, MAE = {lgb_cv_mae:.6f}")
    logger.info(f"Overall CV CatBoost: RMSE = {cb_cv_rmse:.6f}, MAE = {cb_cv_mae:.6f}")
    
    # Blended OOF
    oof_blend = 0.5 * oof_lgb + 0.5 * oof_cb
    blend_cv_rmse = np.sqrt(mean_squared_error(y_train, oof_blend))
    blend_cv_mae = mean_absolute_error(y_train, oof_blend)
    logger.info(f"Overall CV Ensemble Blend (50/50): RMSE = {blend_cv_rmse:.6f}, MAE = {blend_cv_mae:.6f}")
    
    # Combine predictions
    final_test_preds = 0.5 * test_preds_lgb + 0.5 * test_preds_cb
    
    # Ensure no predictions are negative (demand is non-negative)
    final_test_preds = np.clip(final_test_preds, 0, None)
    
    # Feature importances
    feature_imp_df = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': lgb_importances
    }).sort_values(by='Importance', ascending=False)
    
    return final_test_preds, oof_blend, blend_cv_rmse, feature_imp_df
