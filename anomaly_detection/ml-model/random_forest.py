import pandas as pd
import numpy as np
import time
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# ========== ML-Based AMT Anomaly Detection System ==========
""" 
Uses a Random Forest classifier trained on sensor data to 
detect anomaly severity and recommend correction actions. 
5-fold cross-validation is used due to the limited dataset size 
of 60 samples.
"""

# ========== Feature and Label Columns ==========

FEATURES = ['delay_ms', 'clutch_temp_c', 'torque_var_pct', 'rpm_diff']
SEVERITY_COL = 'severity'
ACTION_COL   = 'action'

# ========== Load and Prepare Data ==========

def prepare_data(df):
    """
    Prepare features and labels from the dataset.
    Encodes string labels to integers for sklearn.
    Returns X, y_severity, y_action, encoders
    """
    X = df[FEATURES].values

    # Encode severity labels
    severity_encoder = LabelEncoder()
    y_severity = severity_encoder.fit_transform(df[SEVERITY_COL])

    # Encode action labels
    action_encoder = LabelEncoder()
    y_action = action_encoder.fit_transform(df[ACTION_COL])

    return X, y_severity, y_action, severity_encoder, action_encoder


# ========== Cross Validation Evaluation ==========

def cross_validate_model(X, y, label, n_splits=5):
    """
    Perform k-fold cross validation on the dataset.
    Returns mean accuracy and std across folds.
    """
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=10
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy')

    print(f"\n{label} - {n_splits}-Fold Cross Validation:")
    for i, score in enumerate(scores):
        print(f"  Fold {i+1}: {score*100:.2f}%")
    print(f"  Mean Accuracy : {scores.mean()*100:.2f}%")
    print(f"  Std Deviation : {scores.std()*100:.2f}%")

    return scores


# ========== Train Final Model on Full Dataset ==========

def train_final_model(X, y_severity, y_action):
    """
    Train final Random Forest models on the full dataset.
    Used for inference time measurement and predictions.
    """
    severity_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=10
    )
    severity_model.fit(X, y_severity)

    action_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=10
    )
    action_model.fit(X, y_action)

    return severity_model, action_model


# ========== Evaluate on Dataset ==========

def evaluate(df, severity_model, action_model, severity_encoder, action_encoder):
    """
    Run the ML system on the full dataset.
    Returns results dataframe and inference times.
    """
    X = df[FEATURES].values
    results = []
    inference_times = []

    for i, row in df.iterrows():
        x = np.array([[row['delay_ms'], row['clutch_temp_c'],
                       row['torque_var_pct'], row['rpm_diff']]])

        start = time.perf_counter()
        pred_severity_enc = severity_model.predict(x)[0]
        pred_action_enc   = action_model.predict(x)[0]
        end = time.perf_counter()

        inference_times.append((end - start) * 1000)

        pred_severity = severity_encoder.inverse_transform([pred_severity_enc])[0]
        pred_action   = action_encoder.inverse_transform([pred_action_enc])[0]

        results.append({
            'id'                : row['id'],
            'actual_severity'   : row['severity'],
            'predicted_severity': pred_severity,
            'actual_action'     : row['action'],
            'predicted_action'  : pred_action,
            'severity_correct'  : row['severity'] == pred_severity,
            'action_correct'    : row['action'] == pred_action,
            'inference_time_ms' : (end - start) * 1000
        })

    return pd.DataFrame(results), inference_times


def print_metrics(results_df, inference_times):
    """
    Print performance metrics for the ML system.
    """
    print("\n" + "="*55)
    print("ML-BASED SYSTEM - PERFORMANCE METRICS")
    print("="*55)

    total = len(results_df)

    # Severity metrics
    sev_correct = results_df['severity_correct'].sum()
    sev_acc     = sev_correct / total * 100

    print(f"\nSeverity Detection:")
    print(f"  Correct predictions : {sev_correct}/{total}")
    print(f"  Accuracy            : {sev_acc:.2f}%")
    print(f"  False positives     : {results_df[(results_df['actual_severity']=='Normal') & (results_df['predicted_severity']!='Normal')].shape[0]}")
    print(f"  False negatives     : {results_df[(results_df['actual_severity']!='Normal') & (results_df['predicted_severity']=='Normal')].shape[0]}")

    # Action metrics
    act_correct = results_df['action_correct'].sum()
    act_acc     = act_correct / total * 100

    print(f"\nCorrection Action Recommendation:")
    print(f"  Correct predictions : {act_correct}/{total}")
    print(f"  Accuracy            : {act_acc:.2f}%")
    print(f"  False positives     : {results_df[(results_df['actual_action']=='NO_ACTION') & (results_df['predicted_action']!='NO_ACTION')].shape[0]}")
    print(f"  False negatives     : {results_df[(results_df['actual_action']!='NO_ACTION') & (results_df['predicted_action']=='NO_ACTION')].shape[0]}")

    # Inference time
    print(f"\nInference Time:")
    print(f"  Mean time per sample: {sum(inference_times)/len(inference_times)*1000:.4f} microseconds")
    print(f"  Total inference time: {sum(inference_times):.4f} ms")
    print(f"  Min time            : {min(inference_times)*1000:.4f} microseconds")
    print(f"  Max time            : {max(inference_times)*1000:.4f} microseconds")

    print("="*55)

    return {
        'severity_accuracy' : sev_acc,
        'action_accuracy'   : act_acc,
        'mean_inference_ms' : sum(inference_times)/len(inference_times)
    }


# ========== Main ==========

def main():
    # Load dataset
    df = pd.read_csv('anomaly_detection\data\AMT_Anomaly_Dataset.csv')
    print(f"Dataset loaded: {len(df)} samples")

    # Prepare data
    X, y_severity, y_action, severity_encoder, action_encoder = prepare_data(df)

    # Cross validation
    print("\n" + "="*55)
    print("5-FOLD CROSS VALIDATION RESULTS")
    print("="*55)

    sev_scores = cross_validate_model(X, y_severity, "Severity Detection")
    act_scores = cross_validate_model(X, y_action,   "Action Recommendation")

    # Train final model on full dataset
    print("\nTraining final model on full dataset...")
    severity_model, action_model = train_final_model(
        X, y_severity, y_action
    )
    print("Training complete!")

    # Evaluate
    results_df, inference_times = evaluate(
        df, severity_model, action_model,
        severity_encoder, action_encoder
    )

    # Print metrics
    metrics = print_metrics(results_df, inference_times)

    # Sample predictions
    print("\nSample Predictions (first 10 rows):")
    print(results_df[['id','actual_severity','predicted_severity',
                       'actual_action','predicted_action',
                       'severity_correct','action_correct']].head(10).to_string(index=False))

    return results_df, metrics


if __name__ == "__main__":
    main()