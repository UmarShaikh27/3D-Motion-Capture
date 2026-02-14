"""
generate_template.py

Generate motion template from training data.
Requires: motion_analyzer.py
"""

from motion_analyzer_class import MotionAnalyzer, load_trajectory_from_excel
from pathlib import Path
from datetime import datetime


# ========== CONFIGURATION ==========

# Data folder
FOLDER = r'C:\Users\Umar Shaikh\OneDrive - Habib University\SEM 7\Capstone\Real-time-3DposeTracking-Unity3D-UnityChan-master\Getposedata\output_excel'

# Training files (recordings of correct motion)
TRAINING_FILES = [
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

# Excel sheet containing 3D coordinates (0-based index)
SHEET_NUM = 2  # Sheet 3 in Excel = index 2

# Body segment to analyze
SEGMENT = 'Wrist_3D'
SIDE = 'Right'

# Template parameters
TARGET_LENGTH = 100      # Number of points in template
SMOOTHING_WINDOW = 7     # Noise reduction (5, 7, 9, or 11)

# Output filename (without extension)
OUTPUT_FILENAME = 'wrist_motion_template'

# Output folder for templates
TEMPLATES_FOLDER = 'templates'

# ===================================


def main():
    """Main template generation workflow."""
    
    print("\n" + "="*60)
    print("MOTION TEMPLATE GENERATOR")
    print("="*60)
    print(f"Segment: {SIDE} {SEGMENT}")
    print(f"Training files: {len(TRAINING_FILES)}")
    print(f"Target length: {TARGET_LENGTH} points")
    print(f"Smoothing window: {SMOOTHING_WINDOW}")
    print("="*60 + "\n")
    
    # Initialize analyzer
    analyzer = MotionAnalyzer(
        target_length=TARGET_LENGTH,
        smoothing_window=SMOOTHING_WINDOW
    )
    
    # Load training data
    print("Loading training data...\n")
    training_trajectories = []
    
    for i, filename in enumerate(TRAINING_FILES, start=1):
        filepath = Path(FOLDER) / filename
        try:
            traj = load_trajectory_from_excel(
                filepath, 
                sheet_name=SHEET_NUM,
                segment=SEGMENT,
                side=SIDE
            )
            training_trajectories.append(traj)
            print(f"✓ [{i}/{len(TRAINING_FILES)}] Loaded {filename}")
            print(f"    → {len(traj)} points")
        except Exception as e:
            print(f"✗ [{i}/{len(TRAINING_FILES)}] Failed to load {filename}")
            print(f"    → Error: {e}")
    
    if len(training_trajectories) == 0:
        print("\n✗ No valid training data loaded. Exiting.")
        return
    
    print(f"\n✓ Successfully loaded {len(training_trajectories)}/{len(TRAINING_FILES)} files")
    
    # Create template
    template = analyzer.create_template(training_trajectories, verbose=True)
    
    # Create templates folder if it doesn't exist
    templates_path = Path(TEMPLATES_FOLDER)
    templates_path.mkdir(exist_ok=True)
    
    # Generate timestamped filename
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename_with_timestamp = f"{OUTPUT_FILENAME}_{timestamp_str}"
    output_filepath = templates_path / output_filename_with_timestamp
    
    # Save template
    print(f"Saving template as '{output_filename_with_timestamp}'...\n")
    analyzer.save_template(str(output_filepath), verbose=True)
    
    print("\n" + "="*60)
    print("FILES CREATED:")
    print("="*60)
    print(f"1. {output_filename_with_timestamp}.npy  - Template (NumPy format)")
    print(f"2. {output_filename_with_timestamp}.csv  - Template (CSV format, for Unity)")
    print(f"3. {output_filename_with_timestamp}.pkl  - Configuration (Python format)")
    print(f"4. {output_filename_with_timestamp}.json - Configuration (JSON format)")
    print("\nLocation: templates/")
    print("="*60 + "\n")
    
    print("✓ Template generation complete!")
    print("\nNext step: Use evaluate_motion.py to score new motions.\n")


if __name__ == "__main__":
    main()