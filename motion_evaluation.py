"""
motion_evaluation.py

Evaluate new motion attempts against saved template.
Uses DTW (path similarity) + SPARC (smoothness) scoring - same as scoring_sparc_dtw.py
Requires: motion_analyzer_class.py, tslearn.metrics, scipy.fftpack
"""

from motion_analyzer_class import load_trajectory_from_excel
from tslearn.metrics import dtw_path
from scipy.fftpack import fft
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import glob


# ========== CONFIGURATION ==========

# Template file (Excel format) - uses normalized data
TEMPLATE_PATH = r'C:\Users\Umar Shaikh\OneDrive - Habib University\SEM 7\Capstone\Real-time-3DposeTracking-Unity3D-UnityChan-master\Getposedata\output_excel\norm_FK_temp_Umar.xlsx'

# Data folder
FOLDER = r'C:\Users\Umar Shaikh\OneDrive - Habib University\SEM 7\Capstone\Real-time-3DposeTracking-Unity3D-UnityChan-master\Getposedata\output_excel'

# Test file (new motion attempt to evaluate)
# If empty, will use the latest file from FOLDER
TEST_FILE = ''

# Excel sheet containing 3D coordinates (0-based index)
SHEET_NUM = 0  # Sheet 1 (All_Data) in Excel = index 0

# Body segment to analyze - uses NORMALIZED coordinates
SEGMENT = 'Wrist_3D_Norm'
SIDE = 'Right'

# DTW parameters
DTW_RADIUS = 10  # Sakoe-Chiba radius constraint

# Visualization
SHOW_PLOTS = True

# ===================================


def get_latest_excel_file(folder):
    """Get the most recent Excel file from the folder, excluding temp files."""
    pattern = os.path.join(folder, "*.xlsx")
    files = glob.glob(pattern)
    # Filter out temporary files (starting with ~$)
    files = [f for f in files if not os.path.basename(f).startswith('~$')]
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def calculate_sparc_score(position_data, fs=60):
    """
    Computes the Spectral Arc Length (SPARC) smoothness metric from 3D coordinates.
    Lower (more negative) values = smoother motion.
    
    Parameters:
    - position_data: (N, 3) array of x, y, z positions.
    - fs: Sampling frequency (Hz).
    
    Returns:
    - sparc_score: Arc length of the normalized spectrum (negative value).
    """
    # Calculate velocity from positions
    velocity = np.diff(position_data, axis=0) * fs
    
    # Calculate speed profile (Euclidean norm)
    speed = np.sqrt(np.sum(velocity**2, axis=1))
    
    # Standard SPARC parameters
    padlevel = 4
    fc = 10.0
    amp_th = 0.05
    
    # Zero-padding for FFT
    n = len(speed)
    n_fft = int(2**(np.ceil(np.log2(n)) + padlevel))
    
    # Compute normalized magnitude spectrum
    freq = np.arange(n_fft) * (fs / n_fft)
    spectrum = np.abs(fft(speed, n_fft))
    normalized_spectrum = spectrum / np.max(spectrum)
    
    # Filter indices
    fc_idx = np.where(freq <= fc)[0][-1]
    th_idx = np.where(normalized_spectrum[:fc_idx+1] >= amp_th)[0][-1]
    
    # Extract relevant portion
    f_final = freq[:th_idx+1]
    s_final = normalized_spectrum[:th_idx+1]
    
    # Calculate arc length
    df = f_final[1] - f_final[0]
    ds = np.diff(s_final)
    
    term1 = (1.0 / fc)**2
    term2 = (ds / df)**2
    
    arc_length = -np.sum(np.sqrt(term1 + term2)) * df
    
    return round(arc_length, 4)


def calculate_dtw_score(template, query, radius=10):
    """
    DTW-based path similarity scoring.
    Score = 100 / (1 + RMSE)
    
    Parameters:
    - template: Reference 3D trajectory (N, 3)
    - query: Attempted 3D trajectory (M, 3)
    - radius: Sakoe-Chiba constraint radius
    
    Returns:
    - score: DTW-based similarity score (0-100)
    - rmse: Root mean square error
    """
    # Center both trajectories
    template_centered = template - np.mean(template, axis=0)
    query_centered = query - np.mean(query, axis=0)
    
    # Compute DTW with Sakoe-Chiba constraint
    optimal_path, sim_dist = dtw_path(template_centered, query_centered, 
                                      global_constraint="sakoe_chiba", 
                                      sakoe_chiba_radius=radius)
    
    # Score: 100 / (1 + RMSE)
    path_length = len(optimal_path)
    rmse = sim_dist / np.sqrt(path_length)
    score = 100 / (1 + rmse)
    
    return round(score, 2), round(rmse, 4)


def visualize_evaluation(template_traj, attempt_traj_unnorm=None, attempt_traj_norm=None, 
                        dtw_score_unnorm=None, dtw_score_norm=None,
                        sparc_ref=None, sparc_attempt_unnorm=None, sparc_attempt_norm=None, title=None):
    """
    Visualize evaluation result: Template vs Your Attempt.
    Can show unnormalized, normalized, or both trajectories.
    
    Args:
        template_traj: Reference trajectory (N, 3)
        attempt_traj_unnorm: Attempted trajectory unnormalized (M, 3) or None
        attempt_traj_norm: Attempted trajectory normalized (M, 3) or None
        dtw_score_unnorm: DTW score for unnormalized or None
        dtw_score_norm: DTW score for normalized or None
        sparc_ref: SPARC score for template
        sparc_attempt_unnorm: SPARC score for unnormalized attempt or None
        sparc_attempt_norm: SPARC score for normalized attempt or None
        title: Plot title
    """
    # Determine number of subplots needed
    num_plots = 1
    if attempt_traj_unnorm is not None and attempt_traj_norm is not None:
        num_plots = 2
    
    fig = plt.figure(figsize=(15 if num_plots == 2 else 10, 8))
    
    if num_plots == 2:
        # Two subplots: unnormalized and normalized
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        
        # Plot unnormalized
        ax1.plot(template_traj[:, 0], template_traj[:, 1], template_traj[:, 2],
                'k-', linewidth=2.5, label='Template', alpha=0.8)
        ax1.plot(attempt_traj_unnorm[:, 0], attempt_traj_unnorm[:, 1], attempt_traj_unnorm[:, 2],
                'r--', linewidth=2, label='Your Attempt', alpha=0.8)
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.legend(fontsize=10)
        ax1.grid(True)
        
        score_text_unnorm = f"Unnormalized Coordinates:\n"
        score_text_unnorm += f"DTW Score: {dtw_score_unnorm:.1f}/100\n"
        score_text_unnorm += f"Your SPARC: {sparc_attempt_unnorm:.4f}"
        ax1.set_title(score_text_unnorm, fontsize=10, fontweight='bold')
        
        # Plot normalized
        ax2.plot(template_traj[:, 0], template_traj[:, 1], template_traj[:, 2],
                'k-', linewidth=2.5, label='Template', alpha=0.8)
        ax2.plot(attempt_traj_norm[:, 0], attempt_traj_norm[:, 1], attempt_traj_norm[:, 2],
                'b--', linewidth=2, label='Your Attempt (Normalized)', alpha=0.8)
        
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_zlabel('Z (m)')
        ax2.legend(fontsize=10)
        ax2.grid(True)
        
        score_text_norm = f"Normalized Coordinates:\n"
        score_text_norm += f"DTW Score: {dtw_score_norm:.1f}/100\n"
        score_text_norm += f"Your SPARC: {sparc_attempt_norm:.4f}"
        ax2.set_title(score_text_norm, fontsize=10, fontweight='bold')
        
    else:
        # Single plot
        ax = fig.add_subplot(111, projection='3d')
        
        ax.plot(template_traj[:, 0], template_traj[:, 1], template_traj[:, 2],
                'k-', linewidth=2.5, label='Template', alpha=0.8)
        
        if attempt_traj_unnorm is not None:
            ax.plot(attempt_traj_unnorm[:, 0], attempt_traj_unnorm[:, 1], attempt_traj_unnorm[:, 2],
                    'r--', linewidth=2, label='Your Attempt', alpha=0.8)
            score_text = f"DTW Score: {dtw_score_unnorm:.1f}/100\n"
            score_text += f"Template SPARC: {sparc_ref:.4f}\n"
            score_text += f"Your SPARC: {sparc_attempt_unnorm:.4f}"
        else:
            ax.plot(attempt_traj_norm[:, 0], attempt_traj_norm[:, 1], attempt_traj_norm[:, 2],
                    'b--', linewidth=2, label='Your Attempt (Normalized)', alpha=0.8)
            score_text = f"DTW Score: {dtw_score_norm:.1f}/100\n"
            score_text += f"Template SPARC: {sparc_ref:.4f}\n"
            score_text += f"Your SPARC: {sparc_attempt_norm:.4f}"
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.legend(fontsize=12)
        ax.grid(True)
        ax.set_title(score_text, fontsize=11, fontweight='bold')
    
    if title is None:
        title = "Motion Evaluation"
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def main():
    """Main evaluation workflow using DTW + SPARC scoring."""
    
    print("\n" + "="*60)
    print("MOTION EVALUATOR (DTW + SPARC Scoring)")
    print("="*60)
    print(f"Template: {TEMPLATE_PATH}")
    print(f"Segment: {SIDE} {SEGMENT}")
    print("="*60 + "\n")
    
    # Load template normalized data
    print("Loading template (normalized)...\n")
    try:
        df_template = pd.read_excel(TEMPLATE_PATH, sheet_name=SHEET_NUM)
        
        # Extract normalized wrist columns
        template_x_col = f'{SIDE}_{SEGMENT}_X'
        template_y_col = f'{SIDE}_{SEGMENT}_Y'
        template_z_col = f'{SIDE}_{SEGMENT}_Z'
        
        template_traj = df_template[[template_x_col, template_y_col, template_z_col]].dropna().values/1000
        print(f"Loaded template with {len(template_traj)} points")
        print(f"Columns: {template_x_col}, {template_y_col}, {template_z_col}\n")
    except Exception as e:
        print(f"✗ Error loading template: {e}")
        print(f"  Available columns in template:")
        try:
            df_template = pd.read_excel(TEMPLATE_PATH, sheet_name=SHEET_NUM)
            print(f"  {list(df_template.columns)}\n")
        except:
            pass
        return
    
    # Load test data
    print("Loading test data...\n")
    
    # Determine which file to evaluate
    if TEST_FILE and TEST_FILE.strip():
        test_file = TEST_FILE
        filepath = TEST_FILE
    else:
        # Auto-detect latest file
        latest = get_latest_excel_file(FOLDER)
        if not latest:
            print("✗ Error: No Excel files found in output_excel folder")
            return
        test_file = os.path.basename(latest)
        filepath = latest
    
    print(f"Evaluating: {test_file}\n")
    
    try:
        df_test = pd.read_excel(filepath, sheet_name=SHEET_NUM)
        
        # Try to load unnormalized coordinates
        attempt_traj_unnorm = None
        test_x_col_unnorm = f'{SIDE}_Wrist_3D_X'
        test_y_col_unnorm = f'{SIDE}_Wrist_3D_Y'
        test_z_col_unnorm = f'{SIDE}_Wrist_3D_Z'
        
        if all(col in df_test.columns for col in [test_x_col_unnorm, test_y_col_unnorm, test_z_col_unnorm]):
            attempt_traj_unnorm = df_test[[test_x_col_unnorm, test_y_col_unnorm, test_z_col_unnorm]].dropna().values/1000
            print(f"Loaded unnormalized attempt with {len(attempt_traj_unnorm)} points")
        else:
            print("Unormalized not loaded")
        # Try to load normalized coordinates
        attempt_traj_norm = None
        test_x_col_norm = f'{SIDE}_{SEGMENT}_X'
        test_y_col_norm = f'{SIDE}_{SEGMENT}_Y'
        test_z_col_norm = f'{SIDE}_{SEGMENT}_Z'
        
        if all(col in df_test.columns for col in [test_x_col_norm, test_y_col_norm, test_z_col_norm]):
            attempt_traj_norm = df_test[[test_x_col_norm, test_y_col_norm, test_z_col_norm]].dropna().values/1000
            print(f"Loaded normalized attempt with {len(attempt_traj_norm)} points")
        else:
            print("Normalized not loaded")
        if attempt_traj_unnorm is None and attempt_traj_norm is None:
            print(f"✗ Could not find any attempt coordinates")
            print(f"  Available columns:")
            print(f"  {list(df_test.columns)}\n")
            return
        
        print()
    except Exception as e:
        print(f"✗ Failed to load {test_file}")
        print(f"  Error: {e}\n")
        return
    
    # Calculate scores
    print(f"{'='*60}")
    print(f"CALCULATING SCORES")
    
    # Template smoothness (single value)
    template_sparc = calculate_sparc_score(template_traj, fs=60)
    
    dtw_score_unnorm = None
    sparc_attempt_unnorm = None
    dtw_score_norm = None
    sparc_attempt_norm = None
    
    # Calculate scores for unnormalized if available
    if attempt_traj_unnorm is not None:
        dtw_score_unnorm, rmse_unnorm = calculate_dtw_score(template_traj, attempt_traj_unnorm, radius=DTW_RADIUS)
        sparc_attempt_unnorm = calculate_sparc_score(attempt_traj_unnorm, fs=60)
        
        print(f"UNNORMALIZED COORDINATES:")
        print(f"  DTW Path Similarity Score: {dtw_score_unnorm:.1f}/100 (RMSE: {rmse_unnorm:.4f})")
        print(f"  Your Smoothness (SPARC): {sparc_attempt_unnorm:.4f}\n")
    
    # Calculate scores for normalized if available
    if attempt_traj_norm is not None:
        dtw_score_norm, rmse_norm = calculate_dtw_score(template_traj, attempt_traj_norm, radius=DTW_RADIUS)
        sparc_attempt_norm = calculate_sparc_score(attempt_traj_norm, fs=60)
        
        print(f"NORMALIZED COORDINATES (Scale-Invariant):")
        print(f"  DTW Path Similarity Score: {dtw_score_norm:.1f}/100 (RMSE: {rmse_norm:.4f})")
        print(f"  Your Smoothness (SPARC): {sparc_attempt_norm:.4f}\n")
    
    # Print template smoothness
    print(f"TEMPLATE SMOOTHNESS (SPARC): {template_sparc:.4f}\n")
    
    # Interpretation
    print(f"Interpretation:")
    print(f"  - DTW Score: Higher = better path match (0-100)")
    print(f"  - SPARC: More negative = smoother motion")
    if attempt_traj_unnorm is not None and attempt_traj_norm is not None:
        print(f"  - Use NORMALIZED scores for cross-person (scale-independent) comparison")
        print(f"  - Use UNNORMALIZED scores for absolute distance accuracy")
    print(f"\n{'='*60}\n")
    
    # Visualize
    if SHOW_PLOTS:
        print("Generating 3D visualization...\n")
        visualize_evaluation(template_traj, 
                           attempt_traj_unnorm=attempt_traj_unnorm,
                           attempt_traj_norm=attempt_traj_norm,
                           dtw_score_unnorm=dtw_score_unnorm,
                           dtw_score_norm=dtw_score_norm,
                           sparc_ref=template_sparc,
                           sparc_attempt_unnorm=sparc_attempt_unnorm,
                           sparc_attempt_norm=sparc_attempt_norm,
                           title=test_file)
    
    print("Evaluation complete!\n")




if __name__ == "__main__":
    main()