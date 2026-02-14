import numpy as np
import pandas as pd
import re
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from tslearn.metrics import dtw_path
from scipy.fftpack import fft

def add_awgn(data, std_dev=0.01):
    """
    Adds Additive White Gaussian Noise to the kinematic data.
    """
    noise = np.random.normal(0, std_dev, data.shape)
    return data + noise

def get_arm_side(filename):
    """Detects if the file is for Left (L) or Right (R) arm from filename."""
    if "(L)" in filename.upper():
        return "Left"
    elif "(R)" in filename.upper():
        return "Right"
    else:
        return "Left"

def extract_hand_data(file_path):
    """
    Reads 3D coordinate data from Excel file.
    Supports:
    - New format: "All_Data" sheet with {Side}_Wrist_3D_X/Y/Z columns
    - Legacy format: "3D_Coordinates", "Template" sheets with X, Y, Z columns
    """
    side = get_arm_side(os.path.basename(file_path))
    side = "Right"
    df = None
    
    # Try different sheets (All_Data first for new format)
    for sheet_name in ["All_Data", "3D_Coordinates", "Template", None]:
        try:
            if sheet_name is None:
                df = pd.read_excel(file_path)
            else:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
            break
        except Exception:
            continue
    
    if df is None:
        raise ValueError(f"Could not read Excel file: {file_path}")
    
    # Try template format first (X, Y, Z columns)
    if 'X' in df.columns and 'Y' in df.columns and 'Z' in df.columns:
        return df[['X', 'Y', 'Z']].dropna().values
    
    # Fall back to motion capture format (Side_Wrist_3D_X/Y/Z)
    cols = [f"{side}_Wrist_3D_X", f"{side}_Wrist_3D_Y", f"{side}_Wrist_3D_Z"]
    for col in cols:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in {file_path}. Available columns: {list(df.columns)}")
            
    return df[cols].dropna().values

def extract_hand_data_norm(file_path):
    """
    Reads 3D coordinate data from Excel file.
    Supports:
    - New format: "All_Data" sheet with {Side}_Wrist_3D_X/Y/Z columns
    - Legacy format: "3D_Coordinates", "Template" sheets with X, Y, Z columns
    """
    side = get_arm_side(os.path.basename(file_path))
    side = "Right"
    df = None
    
    # Try different sheets (All_Data first for new format)
    for sheet_name in ["All_Data", "3D_Coordinates", "Template", None]:
        try:
            if sheet_name is None:
                df = pd.read_excel(file_path)
            else:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
            break
        except Exception:
            continue
    
    if df is None:
        raise ValueError(f"Could not read Excel file: {file_path}")
    
    # Try template format first (X, Y, Z columns)
    if 'X' in df.columns and 'Y' in df.columns and 'Z' in df.columns:
        return df[['X', 'Y', 'Z']].dropna().values
    
    # Fall back to motion capture format (Side_Wrist_3D_X/Y/Z)
    cols = [f"{side}_Wrist_3D_Norm_X", f"{side}_Wrist_3D_Norm_Y", f"{side}_Wrist_3D_Norm_Z"]
    for col in cols:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in {file_path}. Available columns: {list(df.columns)}")
            
    return df[cols].dropna().values

def calculate_sparc_score(position_data, fs=60):
    """
    Computes the Spectral Arc Length (SPARC) smoothness metric from 3D coordinates.
    
    Parameters:
    - position_data: (N, 3) array of x, y, z positions.
    - fs: Sampling frequency (Xsens defaults to 60 or 100 Hz).
    
    Returns:
    - sparc_score: The arc length of the normalized spectrum (negative value).
    """
    # 1. Calculate Velocity from Positions (Finite Difference)
    # v = (p_i+1 - p_i) * fs
    velocity = np.diff(position_data, axis=0) * fs
    
    # 2. Calculate Speed Profile (Euclidean Norm)
    speed = np.sqrt(np.sum(velocity**2, axis=1))
    
    # --- Standard SPARC Implementation ---
    # Parameters based on Balasubramanian et al. (2015)
    padlevel = 4
    fc = 10.0
    amp_th = 0.05
    
    # Zero-padding for FFT
    n = len(speed)
    n_fft = int(2**(np.ceil(np.log2(n)) + padlevel))
    
    # Compute Normalized Magnitude Spectrum
    freq = np.arange(n_fft) * (fs / n_fft)
    spectrum = np.abs(fft(speed, n_fft))
    normalized_spectrum = spectrum / np.max(spectrum)
    
    # Filter indices based on Cutoff Frequency (fc) and Amplitude Threshold (amp_th)
    fc_idx = np.where(freq <= fc)[0][-1]
    
    # Search for the actual cutoff point where amplitude drops below threshold
    # but only look up to fc
    th_idx = np.where(normalized_spectrum[:fc_idx+1] >= amp_th)[0][-1]
    
    # Extract relevant portion of the spectrum
    f_final = freq[:th_idx+1]
    s_final = normalized_spectrum[:th_idx+1]
    
    # Calculate Arc Length
    # dL = sqrt( (1/fc)^2 + (dS/df)^2 ) df
    df = f_final[1] - f_final[0]
    ds = np.diff(s_final)
    
    # arc length component
    term1 = (1.0 / fc)**2
    term2 = (ds / df)**2
    
    arc_length = -np.sum(np.sqrt(term1 + term2)) * df
    
    return round(arc_length, 4)

def calculate_mdtw_score(template, query, radius=10):
    """
    Standard DTW Scoring Logic using RMSE.
    """
    template_centered = template - np.mean(template, axis=0)
    query_centered = query - np.mean(query, axis=0)
    
    optimal_path, sim_dist = dtw_path(template_centered, query_centered, 
                                      global_constraint="sakoe_chiba", 
                                      sakoe_chiba_radius=radius)
    
    path_length = len(optimal_path)
    rmse = sim_dist / np.sqrt(path_length)
    score = 100 / (1 + rmse)
    
    return round(score, 2), rmse

def plot_coordinate_variations(ref_data, pat_data, ref_name="Reference", pat_name="Patient"):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    coords = ['X', 'Y', 'Z']
    for i, ax in enumerate(axes):
        ax.plot(ref_data[:, i], label=f"{ref_name}", color='#1f77b4', linestyle='--')
        ax.plot(pat_data[:, i], label=f"{pat_name}", color='#ff7f0e')
        ax.set_title(f"{coords[i]}-Axis")
        ax.legend()
    plt.tight_layout()
    plt.show()

def plot_3d_comparison(ref_data, pat_data, ref_name="Ref", pat_name="User"):
    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax1.plot(ref_data[:, 0], ref_data[:, 1], ref_data[:, 2])
    ax1.set_title(ref_name)
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.plot(pat_data[:, 0], pat_data[:, 1], pat_data[:, 2], color='orange')
    ax2.set_title(pat_name)
    plt.show()

def run_analysis(reference_path, patient_path, noise_lvl):
    """
    Main entry point for comparing trajectories and calculating smoothness.
    """
    print(f"\n--- Loading Data ---")
    # ref_data = extract_hand_data(reference_path)
    ref_data = extract_hand_data_norm(reference_path)/1000
    pat_data = extract_hand_data(patient_path)/1000
    
    if noise_lvl > 0:
        print(f"Applying AWGN with std_dev: {noise_lvl*100:.1f}cm")
        pat_data = add_awgn(pat_data, std_dev=noise_lvl)
    
    # 1. Path Similarity (DTW)
    dtw_score, avg_error = calculate_mdtw_score(ref_data, pat_data)
    
    # 2. Movement Smoothness (SPARC)
    # fs is 60 based on your 'General Information' snippet
    ref_smoothness = calculate_sparc_score(ref_data, fs=60)
    pat_smoothness = calculate_sparc_score(pat_data, fs=60)
    
    print(f"Reference: {os.path.basename(reference_path)}")
    print(f"Patient:   {os.path.basename(patient_path)}")
    print(f"-------------------------------------------")
    print(f"ACCURACY (DTW Score):      {dtw_score}/100")
    print(f"AVERAGE 3D ERROR:         {round(avg_error * 100, 2)} cm")
    print(f"-------------------------------------------")
    print(f"SMOOTHNESS (Ref SPARC):    {ref_smoothness}")
    print(f"SMOOTHNESS (Patient SPARC): {pat_smoothness}")
    print(f"-------------------------------------------\n")
    
    # Note: SPARC is naturally negative. Closer to 0 is smoother.
    # If Patient SPARC < Ref SPARC, the user is 'shakier' than the expert.
    
    plot_coordinate_variations(ref_data, pat_data)
    plot_3d_comparison(ref_data, pat_data)
    
    return dtw_score, pat_smoothness

if __name__ == "__main__":
    
    # Hardcoded reference file (template)
    reference_file = r'C:\Users\Umar Shaikh\OneDrive - Habib University\SEM 7\Capstone\Real-time-3DposeTracking-Unity3D-UnityChan-master\Getposedata\output_excel\pose_2d_3d_coordinates_20260212_230717.xlsx'
    
    # Get the latest file as patient attempt
    output_dir = r"C:\Users\Umar Shaikh\OneDrive - Habib University\SEM 7\Capstone\Real-time-3DposeTracking-Unity3D-UnityChan-master\Getposedata\output_excel"
    excel_files = [f for f in os.listdir(output_dir) if f.startswith('pose_2d_3d_') and f.endswith('.xlsx')]
    
    if not excel_files:
        raise FileNotFoundError(f"No pose_2d_3d_*.xlsx files found in {output_dir}")
    
    # Get the latest file
    sorted_files = sorted([os.path.join(output_dir, f) for f in excel_files], key=os.path.getmtime, reverse=True)
    patient_file = sorted_files[0]  # Latest as patient attempt
    
    print(f"Reference (Template): {os.path.basename(reference_file)}")
    print(f"Patient (Attempt):    {os.path.basename(patient_file)}")

    noise_lvl = 0.02
    # Test with 2cm tremor noise
    run_analysis(reference_file, patient_file, noise_lvl)