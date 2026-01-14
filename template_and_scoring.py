"""
Lightweight Motion Template Generation & Similarity Evaluation
Uses simple but effective methods: resampling + averaging for template,
Procrustes + Euclidean distance for comparison
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.spatial import procrustes
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from datetime import datetime

class LightweightMotionAnalyzer:
    """
    Fast motion template generation and comparison using:
    1. Temporal normalization (resampling to fixed length)
    2. Simple averaging (no DTW needed)
    3. Procrustes alignment for spatial invariance
    4. Euclidean distance for similarity
    """
    
    def __init__(self, target_length=100, smoothing_window=5):
        """
        Args:
            target_length: Number of points to resample each trajectory to
            smoothing_window: Window size for moving average smoothing (odd number)
        """
        self.target_length = target_length
        self.smoothing_window = smoothing_window
        self.template = None
        self.training_distances = []
        
    def smooth_trajectory(self, trajectory):
        """
        Apply moving average smoothing to reduce noise.
        
        Args:
            trajectory: numpy array of shape (n_points, 3)
            
        Returns:
            Smoothed trajectory
        """
        from scipy.ndimage import uniform_filter1d
        
        smoothed = np.zeros_like(trajectory)
        for dim in range(3):
            smoothed[:, dim] = uniform_filter1d(trajectory[:, dim], 
                                                 size=self.smoothing_window, 
                                                 mode='nearest')
        return smoothed
    
    def resample_trajectory(self, trajectory, smooth=True):
        """
        Resample trajectory to fixed length using linear interpolation.
        
        Args:
            trajectory: numpy array of shape (n_points, 3) for X, Y, Z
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
        
        # Original time indices
        t_original = np.linspace(0, 1, n_points)
        # Target time indices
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
            Aligned trajectory, disparity value
        """
        # Procrustes: finds optimal rotation/scaling to align trajectory to reference
        _, aligned, disparity = procrustes(reference, trajectory)
        return aligned, disparity
    
    def create_template(self, trajectories):
        """
        Create motion template from multiple training examples.
        
        Args:
            trajectories: list of numpy arrays, each (n_points, 3)
            
        Returns:
            Template trajectory of shape (target_length, 3)
        """
        print(f"Creating template from {len(trajectories)} trajectories...")
        
        # Step 1: Resample all to same length
        resampled = []
        for i, traj in enumerate(trajectories):
            try:
                traj_resampled = self.resample_trajectory(traj)
                resampled.append(traj_resampled)
            except Exception as e:
                print(f"Warning: Could not resample trajectory {i}: {e}")
        
        if len(resampled) == 0:
            raise ValueError("No valid trajectories to create template")
        
        # Step 2: Align all to first trajectory (iteratively)
        reference = resampled[0]
        aligned = [reference]
        
        for traj in resampled[1:]:
            traj_aligned, _ = self.align_trajectory(traj, reference)
            aligned.append(traj_aligned)
        
        # Step 3: Simple average
        self.template = np.mean(aligned, axis=0)
        
        # Step 4: Store training distances for normalization
        self.training_distances = []
        for traj in aligned:
            dist = self.compute_distance(traj, self.template, method='euclidean')
            self.training_distances.append(dist)
        
        avg_dist = np.mean(self.training_distances)
        std_dist = np.std(self.training_distances)
        print(f"Template created!")
        print(f"  Mean training distance: {avg_dist:.4f}")
        print(f"  Std training distance: {std_dist:.4f}")
        print(f"  Min/Max: {min(self.training_distances):.4f} / {max(self.training_distances):.4f}")
        
        return self.template
    
    def compute_distance(self, trajectory1, trajectory2, method='frechet'):
        """
        Compute distance between two trajectories.
        
        Args:
            trajectory1, trajectory2: numpy arrays of same shape
            method: 'euclidean', 'frechet', or 'hausdorff'
            
        Returns:
            Distance metric
        """
        if method == 'euclidean':
            # Simple point-to-point distance
            return np.mean(np.linalg.norm(trajectory1 - trajectory2, axis=1))
        
        elif method == 'frechet':
            # Approximate Frechet distance (more robust to noise)
            # Uses maximum of point-to-point distances
            distances = np.linalg.norm(trajectory1 - trajectory2, axis=1)
            # Use 95th percentile instead of max to reduce outlier sensitivity
            return np.percentile(distances, 95)
        
        elif method == 'hausdorff':
            # Hausdorff distance (more robust to outliers)
            from scipy.spatial.distance import directed_hausdorff
            d1 = directed_hausdorff(trajectory1, trajectory2)[0]
            d2 = directed_hausdorff(trajectory2, trajectory1)[0]
            return max(d1, d2)
        
        else:
            raise ValueError(f"Unknown distance method: {method}")
    
    def evaluate_motion(self, trajectory, distance_method='euclidean'):
        """
        Evaluate how similar a new trajectory is to the template.
        
        Args:
            trajectory: numpy array (n_points, 3)
            distance_method: 'euclidean', 'frechet', or 'hausdorff'
            
        Returns:
            dict with score, distance, feedback
        """
        if self.template is None:
            raise ValueError("Must create template first using create_template()")
        
        # Step 1: Resample to template length (with smoothing)
        traj_resampled = self.resample_trajectory(trajectory, smooth=True)
        
        # Step 2: Align to template
        traj_aligned, _ = self.align_trajectory(traj_resampled, self.template)
        
        # Step 3: Compute distance
        distance = self.compute_distance(traj_aligned, self.template, method=distance_method)
        
        # Step 4: Normalize by training performance
        ref_distance = np.mean(self.training_distances)
        std_distance = np.std(self.training_distances)
        
        # Step 5: Score with adjusted normalization
        # Use median + 1 std as reference to be more forgiving
        adjusted_ref = ref_distance + 0.5 * std_distance
        score = 100 * np.exp(-distance / adjusted_ref)
        
        # Step 6: Generate feedback
        if score >= 85:
            feedback = "Excellent form! Try faster tempo."
        elif score >= 70:
            feedback = "Good execution. Focus on smoothness."
        elif score >= 55:
            feedback = "Needs improvement. Watch movement path."
        else:
            feedback = "Poor execution. Redo with guidance."
        
        return {
            'score': score,
            'distance': distance,
            'ref_distance': ref_distance,
            'feedback': feedback,
            'aligned_trajectory': traj_aligned
        }


def load_trajectory_from_excel(filepath, sheet_name, segment='Wrist_3D', side='Right'):
    """
    Load 3D trajectory from Excel file.
    
    Args:
        filepath: path to Excel file
        sheet_name: sheet name or index (0-based)
        segment: body part name
        side: 'Right' or 'Left'
        
    Returns:
        numpy array of shape (n_points, 3)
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


def visualize_results(analyzer, test_trajectories, test_results):
    """
    Visualize template and test trajectories.
    """
    fig = plt.figure(figsize=(15, 5))
    
    # Plot 1: Template with training trajectories
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.plot(analyzer.template[:, 0], analyzer.template[:, 1], analyzer.template[:, 2],
             'k-', linewidth=3, label='Template')
    ax1.set_title('Template Motion')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.legend()
    
    # Plot 2 & 3: Test trajectories
    for idx, (traj, result) in enumerate(zip(test_trajectories, test_results)):
        ax = fig.add_subplot(132 + idx, projection='3d')
        
        # Original trajectory (resampled)
        traj_resampled = analyzer.resample_trajectory(traj)
        ax.plot(traj_resampled[:, 0], traj_resampled[:, 1], traj_resampled[:, 2],
                'b--', linewidth=2, label='Your Attempt', alpha=0.7)
        
        # Template
        ax.plot(analyzer.template[:, 0], analyzer.template[:, 1], analyzer.template[:, 2],
                'k-', linewidth=2.5, label='Template')
        
        # Aligned trajectory
        ax.plot(result['aligned_trajectory'][:, 0],
                result['aligned_trajectory'][:, 1],
                result['aligned_trajectory'][:, 2],
                'r:', linewidth=2, label='Aligned', alpha=0.8)
        
        ax.set_title(f"Test {idx+1}: {result['score']:.1f}/100\n{result['feedback']}")
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
    
    plt.tight_layout()
    plt.show()


# ===== EXAMPLE USAGE =====
if __name__ == "__main__":
    
    # Configuration
    folder = r'C:\Users\Umar Shaikh\OneDrive - Habib University\SEM 7\Capstone\Real-time-3DposeTracking-Unity3D-UnityChan-master\Getposedata\output_excel'
    
    training_files = [
        'pose_2d_3d_coordinates_20260108_133933.xlsx',
        'pose_2d_3d_coordinates_20260108_133843.xlsx',
        'pose_2d_3d_coordinates_20260108_133823.xlsx',
        'pose_2d_3d_coordinates_20260108_133743.xlsx',
        'pose_2d_3d_coordinates_20260108_133723.xlsx',
        'pose_2d_3d_coordinates_20260108_133702.xlsx',
        'pose_2d_3d_coordinates_20260108_133642.xlsx',
        'pose_2d_3d_coordinates_20260108_133619.xlsx',
        'pose_2d_3d_coordinates_20260108_133558.xlsx',
        'pose_2d_3d_coordinates_20260108_133534.xlsx',
    ]
    
    test_files = [
        'pose_2d_3d_coordinates_20260108_133823.xlsx',
        'pose_2d_3d_coordinates_20260108_133843.xlsx',
    ]
    
    sheet_num = 2  # 0-based index (sheet 3 in Excel = index 2)
    
    # Initialize analyzer with smoothing
    analyzer = LightweightMotionAnalyzer(target_length=100, smoothing_window=7)
    
    # Load training data
    print("Loading training data...")
    training_trajectories = []
    for filename in training_files:
        filepath = Path(folder) / filename
        try:
            traj = load_trajectory_from_excel(filepath, sheet_num)
            training_trajectories.append(traj)
            print(f"Loaded {filename}: {len(traj)} points")
        except Exception as e:
            print(f"Failed to load {filename}: {e}")
    
    # Create template
    template = analyzer.create_template(training_trajectories)
    
    # Save template to Excel with timestamp in a dedicated folder
    templates_folder = Path('templates')
    templates_folder.mkdir(exist_ok=True)
    
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    template_filename = f'motion_template_{timestamp_str}.xlsx'
    template_filepath = templates_folder / template_filename
    
    # Create DataFrame from template
    template_df = pd.DataFrame(template, columns=['Right_Wrist_3D_X', 'Right_Wrist_3D_Y', 'Right_Wrist_3D_Z'])
    template_df.to_excel(template_filepath, sheet_name='Template', index=False)
    print(f"Template saved to '{template_filepath}'")
    
    # Load and evaluate test data
    print("\n" + "="*50)
    print("EVALUATING TEST MOTIONS")
    print("="*50)
    
    test_trajectories = []
    test_results = []
    
    for i, filename in enumerate(test_files):
        filepath = Path(folder) / filename
        try:
            traj = load_trajectory_from_excel(filepath, sheet_num)
            result = analyzer.evaluate_motion(traj)
            
            test_trajectories.append(traj)
            test_results.append(result)
            
            print(f"\nTest {i+1}: {filename}")
            print(f"  Score: {result['score']:.1f}/100")
            print(f"  Distance: {result['distance']:.4f}")
            print(f"  Ref Distance: {result['ref_distance']:.4f}")
            print(f"  Ratio: {result['distance']/result['ref_distance']:.2f}")
            print(f"  Feedback: {result['feedback']}")
            
        except Exception as e:
            print(f"✗ Failed to evaluate {filename}: {e}")
    
    # Visualize
    if test_trajectories:
        visualize_results(analyzer, test_trajectories, test_results)