import pandas as pd
import time

# ==========================================
# Rule-Based AMT Anomaly Detection System
# ==========================================
# Uses threshold-based expert rules to detect
# anomaly severity and recommend correction actions.

# ==========================================
# Threshold Constants
# ==========================================

# Severity thresholds
DELAY_MODERATE     = 110   # ms
DELAY_SEVERE       = 150   # ms
TEMP_MODERATE      = 100   # degrees C
TEMP_SEVERE        = 120   # degrees C
TORQUE_MODERATE    = 6.0   # %
TORQUE_SEVERE      = 10.0  # %
RPM_MODERATE       = 90    # rpm diff
RPM_SEVERE         = 160   # rpm diff


# ==========================================
# Rule-Based Detection Function
# ==========================================

def detect_severity(delay_ms, clutch_temp_c, torque_var_pct, rpm_diff):
    """
    Detect anomaly severity based on sensor thresholds.
    Returns: 'Normal', 'Moderate', or 'Severe'
    """
    # Check for Severe conditions
    if (delay_ms >= DELAY_SEVERE or
        clutch_temp_c >= TEMP_SEVERE or
        torque_var_pct >= TORQUE_SEVERE or
        rpm_diff >= RPM_SEVERE):
        return 'Severe'

    # Check for Moderate conditions
    if (delay_ms >= DELAY_MODERATE or
        clutch_temp_c >= TEMP_MODERATE or
        torque_var_pct >= TORQUE_MODERATE or
        rpm_diff >= RPM_MODERATE):
        return 'Moderate'

    # Otherwise Normal
    return 'Normal'


def recommend_action(delay_ms, clutch_temp_c, torque_var_pct, rpm_diff, severity):
    """
    Recommend correction action based on severity and dominant sensor reading.
    Returns the recommended action string.
    """
    if severity == 'Normal':
        return 'NO_ACTION'

    # For Severe - identify the dominant fault
    if severity == 'Severe':
        if rpm_diff >= RPM_SEVERE:
            return 'RPM_SYNC'
        if clutch_temp_c >= TEMP_SEVERE:
            return 'CLUTCH_PRESSURE_RECALIB'
        if torque_var_pct >= TORQUE_SEVERE:
            return 'TORQUE_REDISTRIBUTION'
        if delay_ms >= DELAY_SEVERE:
            return 'SHIFT_TIMING_ADJUST'

    # For Moderate - identify the dominant fault
    if severity == 'Moderate':
        if clutch_temp_c >= TEMP_MODERATE:
            return 'TORQUE_REDISTRIBUTION'
        if delay_ms >= DELAY_MODERATE:
            return 'SHIFT_TIMING_ADJUST'

    return 'NO_ACTION'


def rule_based_system(delay_ms, clutch_temp_c, torque_var_pct, rpm_diff):
    """
    Full rule-based anomaly detection and correction system.
    Returns: (severity, action)
    """
    severity = detect_severity(delay_ms, clutch_temp_c, torque_var_pct, rpm_diff)
    action   = recommend_action(delay_ms, clutch_temp_c, torque_var_pct, rpm_diff, severity)
    return severity, action


# ==========================================
# Evaluate on Dataset
# ==========================================

def evaluate(df):
    """
    Run the rule-based system on the full dataset.
    Returns results dataframe and performance metrics.
    """
    results = []
    inference_times = []

    for _, row in df.iterrows():
        start = time.perf_counter()
        pred_severity, pred_action = rule_based_system(
            row['delay_ms'], row['clutch_temp_c'],
            row['torque_var_pct'], row['rpm_diff']
        )
        end = time.perf_counter()

        inference_times.append((end - start) * 1000)  # convert to ms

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
    Print performance metrics for the rule-based system.
    """
    print("\n" + "="*55)
    print("RULE-BASED SYSTEM - PERFORMANCE METRICS")
    print("="*55)

    total = len(results_df)

    # Severity metrics
    sev_correct = results_df['severity_correct'].sum()
    sev_wrong   = total - sev_correct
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


# ==========================================
# Main
# ==========================================

def main():
    # Load dataset
    df = pd.read_csv('anomaly_detection/data/AMT_Anomaly_Dataset.csv')
    print(f"Dataset loaded: {len(df)} samples")

    # Evaluate
    results_df, inference_times = evaluate(df)

    # Print metrics
    metrics = print_metrics(results_df, inference_times)

    # Show sample predictions
    print("\nSample Predictions (first 10 rows):")
    print(results_df[['id','actual_severity','predicted_severity',
                       'actual_action','predicted_action',
                       'severity_correct','action_correct']].head(10).to_string(index=False))

    return results_df, metrics


if __name__ == "__main__":
    main()
