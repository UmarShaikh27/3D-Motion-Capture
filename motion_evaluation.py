"""
evaluate_motion.py

Evaluate new motion attempts against saved template.
Requires: motion_analyzer.py
"""

from motion_analyzer import MotionAnalyzer, load_trajectory_from_excel
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# ========== CONFIGURATION ==========

# Template file (created by generate_template.py)
TEMPLATE_PATH = 'wrist_motion_template'

# Data folder
FOLDER = r'C:\Users\Umar Shaikh\OneDrive - Habib University\SEM 7\Capstone\Real-time-3DposeTracking-Unity3D-UnityChan-master\Getposedata\output_excel'

# Test files (new motion attempts to evaluate)
TEST_FILES = [
    'pose_2d_3d_coordinates_20260108_133823.xlsx',
    'pose_2d_3d_coordinates_20260108_133843.xlsx',
]

# Excel sheet containing 3D coordinates (0-based index)
SHEET_NUM = 2  # Sheet 3 in Excel = index 2

# Body segment to analyze
SEGMENT = 'Wrist_3D'
SIDE = 'Right'

# Distance metric ('euclidean', 'frechet', or 'hausdorff')
DISTANCE_METHOD = 'euclidean'

# Visualization
SHOW_PLOTS = True

# ===================================


def visualize_evaluation(analyzer, result, title=None):
    """
    Visualize a single evaluation result.
    
    Args:
        analyzer: MotionAnalyzer instance with loaded template
        result: result dictionary from evaluate_motion()
        title: plot title
    """
    fig = plt.figure(figsize=(12, 5))
    
    if title is None:
        title = f"Motion Evaluation - Score: {result['score']:.1f}/100"
    
    # Plot 1: Template vs Resampled (before alignment)
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot(analyzer.template[:, 0], analyzer.template[:, 1], analyzer.template[:, 2],
            'k-', linewidth=2.5, label='Template', alpha=0.8)
    ax1.plot(result['resampled_trajectory'][:, 0],
            result['resampled_trajectory'][:, 1],
            result['resampled_trajectory'][:, 2],
            'b--', linewidth=2, label='Your Attempt (Before Alignment)', alpha=0.7)
    ax1.set_title('Before Alignment')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.legend()
    ax1.grid(True)
    
    # Plot 2: Template vs Aligned
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot(analyzer.template[:, 0], analyzer.template[:, 1], analyzer.template[:, 2],
            'k-', linewidth=2.5, label='Template', alpha=0.8)
    ax2.plot(result['aligned_trajectory'][:, 0],
            result['aligned_trajectory'][:, 1],
            result['aligned_trajectory'][:, 2],
            'r:', linewidth=2, label='Your Attempt (Aligned)', alpha=0.8)
    
    ax2.set_title(f"After Alignment\nScore: {result['score']:.1f}/100 - {result['feedback']}")
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.legend()
    ax2.grid(True)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def visualize_multiple(analyzer, results):
    """
    Visualize multiple evaluation results.
    
    Args:
        analyzer: MotionAnalyzer instance with loaded template
        results: list of result dictionaries
    """
    n = len(results)
    fig = plt.figure(figsize=(15, 5 * ((n + 1) // 2)))
    
    for i, result in enumerate(results):
        ax = fig.add_subplot((n + 1) // 2, 2, i + 1, projection='3d')
        
        # Template
        ax.plot(analyzer.template[:, 0], analyzer.template[:, 1], analyzer.template[:, 2],
               'k-', linewidth=2.5, label='Template', alpha=0.8)
        
        # Attempt
        ax.plot(result['aligned_trajectory'][:, 0],
               result['aligned_trajectory'][:, 1],
               result['aligned_trajectory'][:, 2],
               'r:', linewidth=2, label=result['name'], alpha=0.8)
        
        ax.set_title(f"{result['name']}\nScore: {result['score']:.1f}/100 - {result['feedback']}")
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        ax.grid(True)
    
    plt.tight_layout()
    plt.show()


def main():
    """Main evaluation workflow."""
    
    print("\n" + "="*60)
    print("MOTION EVALUATOR")
    print("="*60)
    print(f"Template: {TEMPLATE_PATH}")
    print(f"Segment: {SIDE} {SEGMENT}")
    print(f"Test files: {len(TEST_FILES)}")
    print(f"Distance method: {DISTANCE_METHOD}")
    print("="*60 + "\n")
    
    # Load template
    analyzer = MotionAnalyzer()
    
    try:
        analyzer.load_template(TEMPLATE_PATH, verbose=True)
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        print("\nMake sure you've run generate_template.py first!")
        return
    
    # Load test data
    print("Loading test data...\n")
    test_trajectories = []
    test_names = []
    
    for i, filename in enumerate(TEST_FILES, start=1):
        filepath = Path(FOLDER) / filename
        try:
            traj = load_trajectory_from_excel(
                filepath,
                sheet_name=SHEET_NUM,
                segment=SEGMENT,
                side=SIDE
            )
            test_trajectories.append(traj)
            test_names.append(filename)
            print(f"[{i}/{len(TEST_FILES)}] Loaded {filename}")
            print(f"{len(traj)} points")
        except Exception as e:
            print(f"[{i}/{len(TEST_FILES)}] Failed to load {filename}")
            print(f"Error: {e}")
    
    if len(test_trajectories) == 0:
        print("\nNo valid test data loaded. Exiting.")
        return
    
    print(f"\nSuccessfully loaded {len(test_trajectories)}/{len(TEST_FILES)} files")
    
    # Evaluate motions
    print(f"\n{'='*60}")
    print(f"EVALUATING {len(test_trajectories)} MOTIONS")
    print(f"{'='*60}\n")
    
    results = []
    for i, (traj, name) in enumerate(zip(test_trajectories, test_names), start=1):
        print(f"[{i}/{len(test_trajectories)}] Evaluating: {name}")
        
        result = analyzer.evaluate_motion(
            traj,
            distance_method=DISTANCE_METHOD,
            verbose=False
        )
        result['name'] = name
        results.append(result)
        
        print(f"Score: {result['score']:.1f}/100 (Grade: {result['grade']})")
        print(f"{result['feedback']}\n")
    
    # Summary
    print(f"{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    scores = [r['score'] for r in results]
    print(f"Average score: {np.mean(scores):.1f}/100")
    print(f"Best score:    {max(scores):.1f}/100 ({results[np.argmax(scores)]['name']})")
    print(f"Worst score:   {min(scores):.1f}/100 ({results[np.argmin(scores)]['name']})")
    print(f"{'='*60}\n")
    
    # Visualize
    if SHOW_PLOTS and len(results) > 0:
        print("Generating visualizations...\n")
        
        # Show first result in detail
        visualize_evaluation(analyzer, results[0], title=results[0]['name'])
        
        # Show all results if more than one
        if len(results) > 1:
            visualize_multiple(analyzer, results)
    
    print("✓ Evaluation complete!\n")


if __name__ == "__main__":
    main()