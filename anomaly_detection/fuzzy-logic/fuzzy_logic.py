import pandas as pd
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import time
import os

# ==========================================
# Fuzzy Logic AMT Anomaly Detection System
# ==========================================
# Uses fuzzy membership functions and rules
# to detect anomaly severity and recommend
# correction actions with gradual transitions
# between severity levels.

# ==========================================
# Step 1 - Define Universe of Discourse
# (the range of possible values for each variable)
# ==========================================

# Input variables
delay     = ctrl.Antecedent(np.arange(60, 201, 1),  'delay')
temp      = ctrl.Antecedent(np.arange(80, 145, 1),  'temp')
torque    = ctrl.Antecedent(np.arange(1, 16, 0.1),  'torque')
rpm       = ctrl.Antecedent(np.arange(30, 215, 1),  'rpm')

# Output variable - severity score (0=Normal, 5=Moderate, 10=Severe)
severity_score = ctrl.Consequent(np.arange(0, 11, 0.1), 'severity_score')

# ==========================================
# Step 2 - Define Membership Functions
# (how much does each value belong to each category)
# ==========================================

# Gear Engagement Delay membership functions
delay['normal']   = fuzz.trimf(delay.universe,   [60, 60, 110])
delay['moderate'] = fuzz.trimf(delay.universe,   [90, 120, 155])
delay['severe']   = fuzz.trimf(delay.universe,   [140, 201, 201])

# Clutch Temperature membership functions
temp['normal']    = fuzz.trimf(temp.universe,    [80, 80, 105])
temp['moderate']  = fuzz.trimf(temp.universe,    [95, 112, 125])
temp['severe']    = fuzz.trimf(temp.universe,    [115, 145, 145])

# Torque Variation membership functions
torque['normal']   = fuzz.trimf(torque.universe,  [1, 1, 6.5])
torque['moderate'] = fuzz.trimf(torque.universe,  [5, 7, 10.5])
torque['severe']   = fuzz.trimf(torque.universe,  [9, 16, 16])

# RPM Mismatch membership functions
rpm['normal']     = fuzz.trimf(rpm.universe,     [30, 30, 95])
rpm['moderate']   = fuzz.trimf(rpm.universe,     [80, 115, 165])
rpm['severe']     = fuzz.trimf(rpm.universe,     [150, 215, 215])

# Severity score output membership functions
severity_score['normal']   = fuzz.trimf(severity_score.universe, [0, 0, 4])
severity_score['moderate'] = fuzz.trimf(severity_score.universe, [3, 5, 7])
severity_score['severe']   = fuzz.trimf(severity_score.universe, [6, 10, 10])

# ==========================================
# Step 3 - Define Fuzzy Rules
# ==========================================

rules = [
    # Normal rules
    ctrl.Rule(delay['normal']   & temp['normal']   & torque['normal']   & rpm['normal'],   severity_score['normal']),

    # Moderate rules
    ctrl.Rule(delay['moderate'] & temp['normal']   & torque['normal']   & rpm['normal'],   severity_score['moderate']),
    ctrl.Rule(delay['normal']   & temp['moderate'] & torque['normal']   & rpm['normal'],   severity_score['moderate']),
    ctrl.Rule(delay['normal']   & temp['normal']   & torque['moderate'] & rpm['normal'],   severity_score['moderate']),
    ctrl.Rule(delay['normal']   & temp['normal']   & torque['normal']   & rpm['moderate'], severity_score['moderate']),
    ctrl.Rule(delay['moderate'] & temp['moderate'],                                        severity_score['moderate']),

    # Severe rules
    ctrl.Rule(delay['severe'],                                                             severity_score['severe']),
    ctrl.Rule(temp['severe'],                                                              severity_score['severe']),
    ctrl.Rule(torque['severe'],                                                            severity_score['severe']),
    ctrl.Rule(rpm['severe'],                                                               severity_score['severe']),
    ctrl.Rule(delay['moderate'] & temp['moderate'] & torque['moderate'],                  severity_score['severe']),
    ctrl.Rule(delay['moderate'] & rpm['moderate'],                                         severity_score['severe']),
]

# Build the control system
severity_ctrl   = ctrl.ControlSystem(rules)
severity_sim    = ctrl.ControlSystemSimulation(severity_ctrl)

# ==========================================
# Step 4 - Defuzzification and Action Selection
# ==========================================

def get_severity_label(score):
    """
    Convert numeric severity score to label.
    0-3.5  -> Normal
    3.5-6.5 -> Moderate
    6.5-10  -> Severe
    """
    if score < 3.5:
        return 'Normal'
    elif score < 6.5:
        return 'Moderate'
    else:
        return 'Severe'


def recommend_action(delay_val, temp_val, torque_val, rpm_val, severity):
    """
    Recommend correction action based on severity
    and dominant sensor reading.
    """
    if severity == 'Normal':
        return 'NO_ACTION'

    if severity == 'Severe':
        if rpm_val >= 160:
            return 'RPM_SYNC'
        if temp_val >= 120:
            return 'CLUTCH_PRESSURE_RECALIB'
        if torque_val >= 10:
            return 'TORQUE_REDISTRIBUTION'
        if delay_val >= 150:
            return 'SHIFT_TIMING_ADJUST'
        # fallback for severe
        dominant = max(
            ('delay',   delay_val / 188),
            ('temp',    temp_val  / 138),
            ('torque',  torque_val / 14),
            ('rpm',     rpm_val   / 210),
            key=lambda x: x[1]
        )[0]
        action_map = {
            'delay'  : 'SHIFT_TIMING_ADJUST',
            'temp'   : 'CLUTCH_PRESSURE_RECALIB',
            'torque' : 'TORQUE_REDISTRIBUTION',
            'rpm'    : 'RPM_SYNC'
        }
        return action_map[dominant]

    if severity == 'Moderate':
        if temp_val >= 100:
            return 'TORQUE_REDISTRIBUTION'
        if delay_val >= 110:
            return 'SHIFT_TIMING_ADJUST'

    return 'NO_ACTION'


def fuzzy_system(delay_val, temp_val, torque_val, rpm_val):
    """
    Full fuzzy logic anomaly detection and correction system.
    Returns: (severity_label, action, severity_score)
    """
    # Clip inputs to universe bounds to avoid errors
    delay_val  = float(np.clip(delay_val,  60,  200))
    temp_val   = float(np.clip(temp_val,   80,  144))
    torque_val = float(np.clip(torque_val, 1,   15.9))
    rpm_val    = float(np.clip(rpm_val,    30,  214))

    # Set inputs
    severity_sim.input['delay']  = delay_val
    severity_sim.input['temp']   = temp_val
    severity_sim.input['torque'] = torque_val
    severity_sim.input['rpm']    = rpm_val

    # Compute fuzzy output
    severity_sim.compute()
    score = severity_sim.output['severity_score']

    # Defuzzify to label
    severity = get_severity_label(score)

    # Get action
    action = recommend_action(delay_val, temp_val, torque_val, rpm_val, severity)

    return severity, action, score


# ==========================================
# Evaluate on Dataset
# ==========================================

def evaluate(df):
    """
    Run the fuzzy system on the full dataset.
    Returns results dataframe and inference times.
    """
    results = []
    inference_times = []

    for _, row in df.iterrows():
        start = time.perf_counter()
        pred_severity, pred_action, score = fuzzy_system(
            row['delay_ms'], row['clutch_temp_c'],
            row['torque_var_pct'], row['rpm_diff']
        )
        end = time.perf_counter()

        inference_times.append((end - start) * 1000)

        results.append({
            'id'                : row['id'],
            'actual_severity'   : row['severity'],
            'predicted_severity': pred_severity,
            'fuzzy_score'       : round(score, 2),
            'actual_action'     : row['action'],
            'predicted_action'  : pred_action,
            'severity_correct'  : row['severity'] == pred_severity,
            'action_correct'    : row['action'] == pred_action,
            'inference_time_ms' : (end - start) * 1000
        })

    return pd.DataFrame(results), inference_times


def print_metrics(results_df, inference_times):
    """
    Print performance metrics for the fuzzy logic system.
    """
    print("\n" + "="*55)
    print("FUZZY LOGIC SYSTEM - PERFORMANCE METRICS")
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


# ==========================================
# Main
# ==========================================

def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv('anomaly_detection/data/AMT_Anomaly_Dataset.csv')
    print(f"Dataset loaded: {len(df)} samples")

    results_df, inference_times = evaluate(df)
    metrics = print_metrics(results_df, inference_times)

    print("\nSample Predictions (first 10 rows):")
    print(results_df[['id','actual_severity','predicted_severity',
                       'fuzzy_score','actual_action','predicted_action',
                       'severity_correct','action_correct']].head(10).to_string(index=False))

    return results_df, metrics


if __name__ == "__main__":
    main()