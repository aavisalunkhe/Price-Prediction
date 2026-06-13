import pandas as pd
import numpy as np
# import lightgbm as lgb # No longer needed
import xgboost as xgb
import catboost as cb
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error
import time
from tqdm import tqdm
import re
from xgboost.callback import EarlyStopping

# --- Configuration ---
N_FOLDS = 5
TARGET = 'price'

# ==============================================================================
# 1. SMAPE Metric Definition
# ==============================================================================
def smape(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    ratio = np.where(denominator == 0, 0, numerator / denominator)
    return np.mean(ratio) * 100

# ==============================================================================
# 2. Data Loading and Preprocessing
# ==============================================================================
print("Loading data with memory optimization using pandas...")
llm_cols = pd.read_csv('./dataset/llm_features.csv', nrows=0).columns
dtype_map = {col: 'uint8' for col in llm_cols if col.startswith(('dietary_', 'quality_'))}
dtype_map['pack_quantity'] = 'int16'

llm_features_df = pd.read_csv('./dataset/llm_features.csv', dtype=dtype_map)
train_df = pd.read_csv('./dataset/train.csv')
test_df = pd.read_csv('./dataset/test.csv')

train_df = train_df.merge(llm_features_df, on='sample_id', how='left')
test_df = test_df.merge(llm_features_df, on='sample_id', how='left')

print("Preprocessing and creating features on CPU...")
y = train_df[TARGET]
y_log = np.log1p(y)
categorical_features = ['brand', 'product_type', 'primary_category', 'origin']

for col in tqdm(categorical_features, desc="Label Encoding"):
    combined_series = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
    le = LabelEncoder()
    le.fit(combined_series)
    train_df[col] = le.transform(train_df[col].astype(str))
    test_df[col] = le.transform(test_df[col].astype(str))

features_to_use = [col for col in train_df.columns if col not in ['sample_id', 'catalog_content', 'image_link', TARGET]]
train_features = train_df[features_to_use].copy()
test_features = test_df[features_to_use].copy()

# ==============================================================================
# 3. DYNAMIC FIX: Automatically Find and Remove ALL Problematic Columns
# ==============================================================================
print("\nCleaning feature names for compatibility...")

# Step 1: Create a series of what column names WILL BE after sanitization.
sanitized_cols_series = pd.Series([re.sub(r'[\[\]{}:",]', '', col) for col in train_features.columns])

# Step 2: Find which of these sanitized names appear more than once.
problematic_sanitized_names = sanitized_cols_series.value_counts()[sanitized_cols_series.value_counts() > 1].index.tolist()

if problematic_sanitized_names:
    print(f"Found {len(problematic_sanitized_names)} sanitized names that cause duplicates: {problematic_sanitized_names}")
    
    # Step 3: Find all ORIGINAL column names that map to these problematic sanitized names.
    cols_to_drop = [
        orig_col for orig_col in train_features.columns 
        if re.sub(r'[\[\]{}:",]', '', orig_col) in problematic_sanitized_names
    ]
    
    print(f"Removing a total of {len(cols_to_drop)} original columns that create conflicts.")
    train_features.drop(columns=cols_to_drop, inplace=True)
    test_features.drop(columns=cols_to_drop, inplace=True)

# --- Proceed with the final sanitization on the now-clean data ---
sanitized_train_cols = [re.sub(r'[\[\]{}:",]', '', col) for col in train_features.columns]
train_features.columns = sanitized_train_cols
sanitized_test_cols = [re.sub(r'[\[\]{}:",]', '', col) for col in test_features.columns]
test_features.columns = sanitized_test_cols

print(f"\nUsing {len(train_features.columns)} sanitized and unique features for training.")

# ==============================================================================
# 4. Model Definitions
# ==============================================================================
models = {
    # "LightGBM": lgb.LGBMRegressor(objective='regression_l1', metric='rmse', n_estimators=2000, learning_rate=0.01, feature_fraction=0.8, bagging_fraction=0.8, lambda_l1=0.1, lambda_l2=0.1, num_leaves=31, verbose=-1, n_jobs=-1, seed=42, device='gpu'),
    "XGBoost": xgb.XGBRegressor(objective='reg:squarederror', eval_metric='rmse', n_estimators=2000, learning_rate=0.01, max_depth=7, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, tree_method='gpu_hist'),
    "CatBoost": cb.CatBoostRegressor(iterations=2000, learning_rate=0.02, depth=7, loss_function='RMSE', eval_metric='RMSE', random_seed=42, verbose=0, task_type="GPU")
}

# ==============================================================================
# 5. Model Training and Evaluation Loop
# ==============================================================================
print("\n--- Starting Model Training and Evaluation on GPU ---")
results = []
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

for name, model in tqdm(models.items(), desc="Models"):
    print(f"\nTraining {name}...")
    start_time = time.time()
    oof_predictions_log = np.zeros(train_features.shape[0])
    test_predictions_log = np.zeros(test_features.shape[0])

    # Update categorical features list after potential drops
    original_categorical_features = ['brand', 'product_type', 'primary_category', 'origin']
    categorical_features = [re.sub(r'[\[\]{}:",]', '', cat) for cat in original_categorical_features]
    categorical_features = [cat for cat in categorical_features if cat in train_features.columns]

    for fold, (train_index, val_index) in tqdm(enumerate(kf.split(train_features)), desc="Folds", total=N_FOLDS):
        X_train, X_val = train_features.iloc[train_index], train_features.iloc[val_index]
        y_train_log, y_val_log = y_log.iloc[train_index], y_log.iloc[val_index]

        # The specific LightGBM fit call has been removed.
        if name == "XGBoost":
            # CORRECTED: Use early_stopping_rounds directly
            model.fit(X_train, y_train_log, eval_set=[(X_val, y_val_log)],  verbose=False)
        elif name == "CatBoost":
            model.fit(X_train, y_train_log, eval_set=[(X_val, y_val_log)], verbose=False, cat_features=categorical_features)

        oof_predictions_log[val_index] = model.predict(X_val)
        test_predictions_log += model.predict(test_features) / N_FOLDS

    end_time = time.time()
    oof_predictions = np.expm1(oof_predictions_log)
    oof_predictions[oof_predictions < 0] = 0
    oof_rmse = np.sqrt(mean_squared_error(y, oof_predictions))
    oof_smape = smape(y, oof_predictions)
    results.append({"Model": name, "OOF RMSE": oof_rmse, "OOF SMAPE (%)": oof_smape, "Time (s)": end_time - start_time})

# ==============================================================================
# 6. Model Selection and Final Prediction
# ==============================================================================
print("\n--- Cross-Validation Summary ---")
results_df = pd.DataFrame(results).sort_values(by="OOF SMAPE (%)").reset_index(drop=True)
print(results_df.to_string())

selected_model_name = ""
while selected_model_name not in models:
    print("\nAvailable models:", list(models.keys()))
    selected_model_name = input("Type the name of the model you want to use for the final prediction: ")
    if selected_model_name not in models:
        print(f"'{selected_model_name}' is not a valid model name. Please try again.")

print(f"\n✅ You have selected: {selected_model_name}")
best_model_instance = models[selected_model_name]

print(f"\nRetraining {selected_model_name} on the full training dataset...")
best_model_instance.fit(train_features, y_log)
print("Final model trained successfully.")

print("Generating predictions on the test set...")
final_predictions_log = best_model_instance.predict(test_features)
final_predictions = np.expm1(final_predictions_log)
final_predictions[final_predictions < 0] = 0

# ==============================================================================
# 7. Submission File Generation
# ==============================================================================
print("Creating submission file...")
submission_df = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': final_predictions})
submission_df.to_csv(f'submission_{selected_model_name}.csv', index=False)
print(f"\n🚀 submission_{selected_model_name}.csv file has been created successfully!")
print("Sample of the submission file:")
print(submission_df.head())