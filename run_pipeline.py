import os
import pandas as pd
import numpy as np
from src.utils import get_logger
from src.feature_engineering import build_features
from src.train import run_time_split_validation, train_cv_pipeline

logger = get_logger("run_pipeline")

def main():
    logger.info("="*60)
    logger.info("STARTING DEMAND PREDICTION REGRESSION PIPELINE")
    logger.info("="*60)
    
    # 1. Paths
    base_dir = r"c:\Users\Lahari\OneDrive\Desktop\2026\flipkart"
    data_dir = os.path.join(base_dir, "dataset")
    sub_output_path = os.path.join(base_dir, "submission.csv")
    
    # 2. Build features
    X_train, y_train, X_test, cat_cols, days, minutes = build_features(data_dir)
    
    # 3. Read test indices for formatting the submission file
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    test_indices = test_df['Index'].values
    
    # 4. Run Time-Split Validation
    run_time_split_validation(X_train, y_train, cat_cols, days)
    
    # 5. Run K-Fold Cross-Validation
    test_preds, oof_preds, cv_rmse, feature_imp_df = train_cv_pipeline(X_train, y_train, X_test, cat_cols, n_splits=5)
    
    # 6. Generate final submission
    logger.info(f"Generating submission file at: {sub_output_path}")
    sub = pd.DataFrame({
        'Index': test_indices,
        'demand': test_preds
    })
    
    # Check for NaNs or negative predictions (handled in train.py, but safe check)
    assert not sub['demand'].isnull().any(), "Error: Submission demand contains null values!"
    assert (sub['demand'] >= 0).all(), "Error: Submission demand contains negative values!"
    
    sub.to_csv(sub_output_path, index=False)
    logger.info(f"Submission saved successfully! Row count: {len(sub)}")
    
    # 7. Print top 15 features
    logger.info("\n" + "="*50 + "\nTOP 15 FEATURES BY IMPORTANCE (LIGHTGBM):\n" + "="*50)
    print(feature_imp_df.head(15).to_string(index=False))
    logger.info("="*50)
    
    # Save feature importances to CSV for reference
    feature_imp_df.to_csv(os.path.join(base_dir, "feature_importances.csv"), index=False)
    logger.info("Feature importances saved to feature_importances.csv.")
    
    logger.info("="*60)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("="*60)

if __name__ == "__main__":
    main()
