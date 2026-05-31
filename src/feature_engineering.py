import os
import numpy as np
import pandas as pd
from src.utils import get_logger, decode_geohash

logger = get_logger("feature_engineering")

def parse_time(time_str):
    """
    Parses a 'H:M' time string and returns hour, minute, and total minutes from midnight.
    """
    try:
        parts = time_str.split(':')
        h, m = int(parts[0]), int(parts[1])
        return h, m, h * 60 + m
    except Exception as e:
        return 0, 0, 0

def build_features(data_dir):
    """
    Loads train and test datasets, performs advanced feature engineering, 
    and returns X_train, y_train, X_test, and categorical column names.
    """
    logger.info("Loading train.csv and test.csv...")
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    # Save target and Index
    y_train = df_train['demand'].values
    train_indices = df_train['Index'].values
    test_indices = df_test['Index'].values
    
    # Combine datasets for consistent preprocessing
    df_train['is_train'] = 1
    df_test['is_train'] = 0
    df_test['demand'] = np.nan
    
    combined = pd.concat([df_train, df_test], axis=0, ignore_index=True)
    
    logger.info("Parsing temporal features...")
    # Time parsing
    parsed_time = combined['timestamp'].apply(parse_time)
    combined['hour'] = [x[0] for x in parsed_time]
    combined['minute'] = [x[1] for x in parsed_time]
    combined['minutes_from_midnight'] = [x[2] for x in parsed_time]
    
    # Cyclic encoding
    combined['sin_time'] = np.sin(2 * np.pi * combined['minutes_from_midnight'] / 1440.0)
    combined['cos_time'] = np.cos(2 * np.pi * combined['minutes_from_midnight'] / 1440.0)
    
    logger.info("Decoding spatial coordinates from geohashes...")
    # Geohash decoding
    decoded = combined['geohash'].apply(decode_geohash)
    combined['lat'] = [x[0] for x in decoded]
    combined['lon'] = [x[1] for x in decoded]
    
    # Hierarchical spatial grouping
    combined['geohash_5'] = combined['geohash'].str[:5]
    combined['geohash_4'] = combined['geohash'].str[:4]
    
    logger.info("Handling missing values...")
    # Impute categorical features
    cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash_5', 'geohash_4', 'geohash']
    for col in cat_cols:
        combined[col] = combined[col].fillna('Unknown').astype(str)
        
    # Impute missing Temperature based on timestamp mean, fallback to overall median
    temp_by_time = combined.groupby('timestamp')['Temperature'].transform('median')
    combined['Temperature'] = combined['Temperature'].fillna(temp_by_time)
    global_median_temp = combined['Temperature'].median()
    combined['Temperature'] = combined['Temperature'].fillna(global_median_temp)
    
    # Extract only training data to compute Day 48 statistics
    train_only = combined[combined['is_train'] == 1].copy()
    day_48_data = train_only[train_only['day'] == 48]
    
    logger.info("Computing Day 48 static historical features per geohash...")
    # Group by geohash on Day 48
    g48 = day_48_data.groupby('geohash')['demand'].agg(['mean', 'max', 'std', 'count']).reset_index()
    g48.columns = ['geohash', 'demand_mean_48', 'demand_max_48', 'demand_std_48', 'demand_count_48']
    
    # Merge back to combined dataset
    combined = pd.merge(combined, g48, on='geohash', how='left')
    
    # Impute geohash statistics for new geohashes
    global_mean_48 = day_48_data['demand'].mean()
    global_max_48 = day_48_data['demand'].max()
    global_std_48 = day_48_data['demand'].std()
    
    combined['demand_mean_48'] = combined['demand_mean_48'].fillna(global_mean_48)
    combined['demand_max_48'] = combined['demand_max_48'].fillna(global_max_48)
    combined['demand_std_48'] = combined['demand_std_48'].fillna(global_std_48)
    combined['demand_count_48'] = combined['demand_count_48'].fillna(0)
    
    logger.info("Computing same-day baseline features (up to 2:0)...")
    # For each day (48 and 49) and geohash, get demand at 2:0 and mean demand from 0:0 to 2:0.
    # To do this safely and prevent target leakage:
    # 1. Filter rows where minutes_from_midnight <= 120 (which corresponds to 2:0)
    history_0_to_2 = train_only[train_only['minutes_from_midnight'] <= 120]
    
    # Mean demand 0:0 to 2:0
    mean_0_to_2 = history_0_to_2.groupby(['day', 'geohash'])['demand'].mean().reset_index()
    mean_0_to_2.columns = ['day', 'geohash', 'demand_mean_0_to_2']
    
    # Demand at exactly 2:0
    at_2_0 = history_0_to_2[history_0_to_2['timestamp'] == '2:0'][['day', 'geohash', 'demand']].copy()
    at_2_0.columns = ['day', 'geohash', 'demand_at_2_0']
    
    # Merge same-day baseline features back to combined dataset
    combined = pd.merge(combined, mean_0_to_2, on=['day', 'geohash'], how='left')
    combined = pd.merge(combined, at_2_0, on=['day', 'geohash'], how='left')
    
    # Impute same-day baseline features
    # If a geohash is missing demand in 0:0 to 2:0, we fallback to its Day 48 mean.
    combined['demand_mean_0_to_2'] = combined['demand_mean_0_to_2'].fillna(combined['demand_mean_48'])
    combined['demand_at_2_0'] = combined['demand_at_2_0'].fillna(combined['demand_mean_48'])
    
    # Time since 2:0 features
    combined['time_since_2_0'] = combined['minutes_from_midnight'] - 120
    
    # Exponential decay baseline feature:
    # demand_decay_2_0 = demand_at_2_0 * exp(-time_since_2_0 / 240.0) for time_since_2_0 >= 0
    # For time_since_2_0 < 0 (i.e. before 2:0), decay is not relevant, so we use demand_at_2_0 itself.
    combined['demand_decay_2_0'] = combined['demand_at_2_0'] * np.exp(-np.maximum(0, combined['time_since_2_0']) / 240.0)
    
    # Set categorical column types and convert
    for col in cat_cols:
        combined[col] = combined[col].astype('category')
        
    # Split back into train and test
    train_features = combined[combined['is_train'] == 1].copy()
    test_features = combined[combined['is_train'] == 0].copy()
    
    # Columns to drop from training
    drop_cols = ['Index', 'demand', 'is_train', 'timestamp']
    
    feature_cols = [col for col in train_features.columns if col not in drop_cols]
    logger.info(f"Number of generated features: {len(feature_cols)}")
    logger.info(f"Feature list: {feature_cols}")
    
    X_train = train_features[feature_cols]
    X_test = test_features[feature_cols]
    
    return X_train, y_train, X_test, cat_cols, train_features['day'].values, train_features['minutes_from_midnight'].values
