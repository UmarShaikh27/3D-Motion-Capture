"""
motion_analyzer.py

Shared motion analysis classes and utilities.
Import this module in both template generation and evaluation scripts.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.spatial import procrustes
from scipy.ndimage import uniform_filter1d
from pathlib import Path
import pickle
import json


class MotionAnalyzer:
    """
    Core motion analysis functionality shared between template generation
    and motion evaluation.
    """
    
    def __init__(self, target_length=100, smoothing_window=7):
        """
        Initialize motion analyzer.
        
        Args:
            target_length: Number of points to resample trajectories to
            smoothing_window: Window size for moving average smoothing (odd number)
        """
        self.target_length = target_length
        self.smoothing_window = smoothing_window
        self.template = None
        self.training_distances = []
        self.statistics = {}
        
    def smooth_trajectory(self, trajectory):
        """
        Apply moving average smoothing to reduce noise.
        
        Args:
            trajectory: numpy array of shape (n_points, 3)
            
        Returns:
            Smoothed trajectory of same shape
        """
        smoothed = np.zeros_like(trajectory)
        for dim in range(3):
            smoothed[:, dim] = uniform_filter1d(
                trajectory[:, dim], 
                size=self.smoothing_window, 
                mode='nearest'
            )
        return smoothed
    
    def resample_trajectory(self, trajectory, smooth=True):
        """
        Resample trajectory to fixed length using linear interpolation.
        
        Args:
            trajectory: numpy array of shape (n_points, 3)
            smooth: whether to apply smoothing before resampling
            
        Returns:
            Resampled trajectory of shape (target_length, 3)
        """
        # Apply smoothing first if requested
        if smooth and self.smoothing_window > 1:
            trajectory = self.smooth_trajectory(trajectory)
        
        n_points = len(trajectory)
        if n_points < 2:
            raise ValueError("Trajectory must have at least 2 points")
        
        # Create time indices
        t_original = np.linspace(0, 1, n_points)
        t_target = np.linspace(0, 1, self.target_length)
        
        # Interpolate each dimension
        resampled = np.zeros((self.target_length, 3))
        for dim in range(3):
            f = interp1d(t_original, trajectory[:, dim], kind='linear')
            resampled[:, dim] = f(t_target)
        
        return resampled
    
    def align_trajectory(self, trajectory, reference):
        """
        Align trajectory to reference using Procrustes analysis.
        Removes translation, rotation, and scaling differences.
        
        Args:
            trajectory: numpy array (n_points, 3)
            reference: numpy array (n_points, 3)
            
        Returns:
            aligned: Aligned trajectory
            disparity: Disparity value (measure of difference)
        """
        _, aligned, disparity = procrustes(reference, trajectory)
        return aligned, disparity
    
    def compute_distance(self, trajectory1, trajectory2, method='euclidean'):
        """
        Compute distance between two trajectories.
        
        Args:
            trajectory1, trajectory2: numpy arrays of same shape
            method: 'euclidean', 'frechet', or 'hausdorff'
            
        Returns:
            Distance value
        """
        if method == 'euclidean':
            # Average point-to-point distance
            return np.mean(np.linalg.norm(trajectory1 - trajectory2, axis=1))
        
        elif method == 'frechet':
            # Approximate Frechet distance using 95th percentile
            # More robust to outliers than max
            distances = np.linalg.norm(trajectory1 - trajectory2, axis=1)
            return np.percentile(distances, 95)
        
        elif method == 'hausdorff':
            # Hausdorff distance (symmetric)
            from scipy.spatial.distance import directed_hausdorff
            d1 = directed_hausdorff(trajectory1, trajectory2)[0]
            d2 = directed_hausdorff(trajectory2, trajectory1)[0]
            return max(d1, d2)
        
        else:
            raise ValueError(f"Unknown distance method: {method}")
    
    def create_template(self, trajectories, verbose=True):
        """
        Create motion template from multiple training examples.
        
        Args:
            trajectories: list of numpy arrays, each (n_points, 3)
            verbose: print progress information
            
        Returns:
            Template trajectory of shape (target_length, 3)
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"Creating template from {len(trajectories)} trajectories...")
            print(f"{'='*60}")
        
        # Step 1: Resample all to same length
        resampled = []
        for i, traj in enumerate(trajectories):
            try:
                traj_resampled = self.resample_trajectory(traj)
                resampled.append(traj_resampled)
                if verbose:
                    print(f"✓ Resampled trajectory {i+1}: {len(traj)} → {self.target_length} points")
            except Exception as e:
                if verbose:
                    print(f"✗ Could not resample trajectory {i+1}: {e}")
        
        if len(resampled) == 0:
            raise ValueError("No valid trajectories to create template")
        
        # Step 2: Align all to first trajectory
        if verbose:
            print("\nAligning trajectories...")
        
        reference = resampled[0]
        aligned = [reference]
        
        for i, traj in enumerate(resampled[1:], start=2):
            traj_aligned, disparity = self.align_trajectory(traj, reference)
            aligned.append(traj_aligned)
            if verbose:
                print(f"✓ Aligned trajectory {i} (disparity: {disparity:.4f})")
        
        # Step 3: Average all aligned trajectories
        self.template = np.mean(aligned, axis=0)
        if verbose:
            print("\n✓ Template created by averaging aligned trajectories")
        
        # Step 4: Compute training distances for normalization
        self.training_distances = []
        for traj in aligned:
            dist = self.compute_distance(traj, self.template, method='euclidean')
            self.training_distances.append(dist)
        
        # Calculate statistics
        self.statistics = {
            'mean_distance': float(np.mean(self.training_distances)),
            'std_distance': float(np.std(self.training_distances)),
            'min_distance': float(min(self.training_distances)),
            'max_distance': float(max(self.training_distances))
        }
        
        if verbose:
            print(f"\n{'='*60}")
            print("Template Statistics:")
            print(f"{'='*60}")
            print(f"Mean training distance:   {self.statistics['mean_distance']:.4f}")
            print(f"Std training distance:    {self.statistics['std_distance']:.4f}")
            print(f"Min distance:             {self.statistics['min_distance']:.4f}")
            print(f"Max distance:             {self.statistics['max_distance']:.4f}")
            print(f"{'='*60}\n")
        
        return self.template
    
    def evaluate_motion(self, trajectory, distance_method='euclidean', skip_alignment=False, verbose=True):
        """
        Evaluate a motion attempt against the template.
        
        Args:
            trajectory: numpy array (n_points, 3)
            distance_method: 'euclidean', 'frechet', or 'hausdorff'
            skip_alignment: if True, compute distance directly without alignment transformation
            verbose: print detailed results
            
        Returns:
            dict with score, distance, feedback, and trajectory
        """
        if self.template is None:
            raise ValueError("No template available. Create or load template first.")
        
        # Resample and smooth
        traj_resampled = self.resample_trajectory(trajectory, smooth=True)
        
        # Align to template or use resampled directly
        if skip_alignment:
            traj_aligned = traj_resampled
            disparity = 0.0
        else:
            traj_aligned, disparity = self.align_trajectory(traj_resampled, self.template)
        
        # Compute distance
        distance = self.compute_distance(traj_aligned, self.template, method=distance_method)
        
        # Get reference statistics
        ref_distance = self.statistics['mean_distance']
        std_distance = self.statistics['std_distance']
        
        # Score with adjusted normalization (more forgiving)
        adjusted_ref = ref_distance + 0.5 * std_distance
        score = 100 * np.exp(-distance / adjusted_ref)
        
        # Generate feedback and grade
        if score >= 85:
            feedback = "Excellent form! Try faster tempo."
            grade = "A"
        elif score >= 70:
            feedback = "Good execution. Focus on smoothness."
            grade = "B"
        elif score >= 55:
            feedback = "Needs improvement. Watch movement path."
            grade = "C"
        else:
            feedback = "Poor execution. Redo with guidance."
            grade = "F"
        
        result = {
            'score': score,
            'grade': grade,
            'distance': distance,
            'ref_distance': ref_distance,
            'disparity': disparity,
            'distance_ratio': distance / ref_distance,
            'feedback': feedback,
            'aligned_trajectory': traj_aligned,
            'resampled_trajectory': traj_resampled
        }
        
        if verbose:
            print(f"\n{'='*60}")
            print("EVALUATION RESULTS")
            print(f"{'='*60}")
            print(f"Score:            {score:.1f}/100 (Grade: {grade})")
            print(f"Distance:         {distance:.4f}")
            print(f"Reference:        {ref_distance:.4f}")
            print(f"Distance Ratio:   {distance/ref_distance:.2f}x")
            print(f"Disparity:        {disparity:.4f}")
            print(f"Feedback:         {feedback}")
            print(f"{'='*60}\n")
        
        return result
    
    def save_template(self, filepath, verbose=True):
        """
        Save template and configuration to files.
        
        Args:
            filepath: Path to save template (without extension)
            verbose: print save information
        """
        if self.template is None:
            raise ValueError("No template to save. Create template first.")
        
        filepath = Path(filepath)
        
        # Save template as numpy array
        template_file = filepath.with_suffix('.npy')
        np.save(template_file, self.template)
        if verbose:
            print(f"✓ Template saved to: {template_file}")
        
        # Save template as CSV (for Unity/other tools)
        csv_file = filepath.with_suffix('.csv')
        np.savetxt(csv_file, self.template, delimiter=',', 
                   header='X,Y,Z', comments='')
        if verbose:
            print(f"✓ Template CSV saved to: {csv_file}")
        
        # Prepare configuration data
        config_data = {
            'config': {
                'target_length': self.target_length,
                'smoothing_window': self.smoothing_window
            },
            'training_distances': self.training_distances,
            'statistics': self.statistics
        }
        
        # Save as pickle (preserves data types)
        pkl_file = filepath.with_suffix('.pkl')
        with open(pkl_file, 'wb') as f:
            pickle.dump(config_data, f)
        if verbose:
            print(f"✓ Configuration saved to: {pkl_file}")
        
        # Save as JSON (human-readable)
        json_file = filepath.with_suffix('.json')
        with open(json_file, 'w') as f:
            json.dump(config_data, f, indent=2)
        if verbose:
            print(f"✓ Configuration (JSON) saved to: {json_file}")
    
    def load_template(self, filepath, verbose=True):
        """
        Load template and configuration from files.
        
        Args:
            filepath: Path to template file (without extension)
            verbose: print load information
        """
        filepath = Path(filepath)
        
        # Load template
        template_file = filepath.with_suffix('.npy')
        if not template_file.exists():
            raise FileNotFoundError(f"Template not found: {template_file}")
        
        self.template = np.load(template_file)
        if verbose:
            print(f"✓ Template loaded from: {template_file}")
            print(f"  → Shape: {self.template.shape}")
        
        # Load configuration
        pkl_file = filepath.with_suffix('.pkl')
        if not pkl_file.exists():
            raise FileNotFoundError(f"Configuration not found: {pkl_file}")
        
        with open(pkl_file, 'rb') as f:
            config_data = pickle.load(f)
        
        # Update instance variables
        self.target_length = config_data['config']['target_length']
        self.smoothing_window = config_data['config']['smoothing_window']
        self.training_distances = config_data['training_distances']
        self.statistics = config_data['statistics']
        
        if verbose:
            print(f"✓ Configuration loaded from: {pkl_file}")
            print(f"  → Target length: {self.target_length}")
            print(f"  → Smoothing window: {self.smoothing_window}")
            print(f"  → Mean training distance: {self.statistics['mean_distance']:.4f}")
            print(f"  → Std training distance: {self.statistics['std_distance']:.4f}\n")
    
    def load_template_from_excel(self, filepath, segment='Wrist_3D', side='Right', sheet_name=0, verbose=True):
        """
        Load template directly from Excel file.
        
        Args:
            filepath: Path to Excel file
            segment: Body segment (e.g., 'Wrist_3D')
            side: 'Right' or 'Left'
            sheet_name: Sheet index or name (default: 0 = All_Data)
            verbose: Print load information
        """
        # Load trajectory from Excel
        filepath = Path(filepath)
        df = pd.read_excel(filepath, sheet_name=sheet_name)
        
        # Construct column names
        x_col = f'{side}_{segment}_X'
        y_col = f'{side}_{segment}_Y'
        z_col = f'{side}_{segment}_Z'
        
        # Extract coordinates
        x = df[x_col].values
        y = df[y_col].values
        z = df[z_col].values
        
        # Remove NaN values
        valid_mask = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
        self.template = np.column_stack([x[valid_mask], y[valid_mask], z[valid_mask]])
        
        if verbose:
            print(f"✓ Template loaded from Excel: {filepath}")
            print(f"  → Segment: {side} {segment}")
            print(f"  → Points: {len(self.template)}")
            print(f"  → Shape: {self.template.shape}")
        
        # Set default configuration
        self.target_length = len(self.template)
        self.smoothing_window = 5
        self.training_distances = []
        self.statistics = {
            'mean_distance': 0.0,
            'std_distance': 1.0
        }
        
        if verbose:
            print(f"  → Target length: {self.target_length}")
            print(f"  → Smoothing window: {self.smoothing_window}\n")


def load_trajectory_from_excel(filepath, sheet_name, segment='Wrist_3D', side='Right'):
    """
    Load 3D trajectory from Excel file.
    
    Args:
        filepath: path to Excel file
        sheet_name: sheet name or index (0-based)
        segment: body part name (e.g., 'Wrist_3D')
        side: 'Right' or 'Left'
        
    Returns:
        numpy array of shape (n_points, 3) containing X, Y, Z coordinates
    """
    df = pd.read_excel(filepath, sheet_name=sheet_name)
    
    # Construct column names
    x_col = f'{side}_{segment}_X'
    y_col = f'{side}_{segment}_Y'
    z_col = f'{side}_{segment}_Z'
    
    # Extract coordinates
    x = df[x_col].values
    y = df[y_col].values
    z = df[z_col].values
    
    # Remove NaN values
    valid_mask = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
    trajectory = np.column_stack([x[valid_mask], y[valid_mask], z[valid_mask]])
    
    return trajectory