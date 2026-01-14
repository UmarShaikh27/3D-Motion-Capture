"""
MediaPipe 2D to 3D Pose Estimation Script
==========================================
Gets 2D coordinates using MediaPipe (like mp_webcam.py) and converts to 3D 
using the pretrained LinearModel. Saves both 2D and 3D coordinates to Excel.

Controls:
  - Press 's' to start/pause recording
  - Press 'q' to quit and save data
"""

import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import time
import os
from datetime import datetime
from scipy.signal import savgol_filter

# Import bone transformation
from CTransform import change_skele_length

# ============ CONFIGURATION VARIABLES ============
# Camera index for DroidCam (usually 0 or 1, adjust if needed)
CAMERA_INDEX = 1

# Output folder for saving files
OUTPUT_FOLDER = "output_excel"

# Output Excel file prefix (timestamp will be added automatically)
OUTPUT_EXCEL_PREFIX = "pose_2d_3d_coordinates"

# Recording duration in seconds (set to None for manual stop with 'q' key)
RECORDING_DURATION = 10

# Frame rate for processing (lower = less data points)
PROCESS_EVERY_N_FRAMES = 1

# Show visualization window
SHOW_VISUALIZATION = True

# MediaPipe detection confidence thresholds
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Path to the pretrained 2D-to-3D model
MODEL_CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "src", "ckpt_best.pth.tar")

# Apply bone length normalization from CTransform
# When True, skeleton bone lengths are normalized to standard lengths before 3D conversion
APPLY_BONE_TRANSFORM = False

# ============ NOISE FILTERING ============
# Enable Savitzky-Golay filtering for smoothing 3D motion capture data
ENABLE_SMOOTHING = True

# Savitzky-Golay filter parameters
# window_length: must be odd and <= data length; use ~11 for typical data
# polyorder: polynomial order (1-3); 2 is good balance of smoothing vs preservation
SAVGOL_WINDOW = 11
SAVGOL_POLYORDER = 2
# ================================================


# ==================== MODEL DEFINITION ====================
class Linear(nn.Module):
    def __init__(self, linear_size, p_dropout=0.5):
        super(Linear, self).__init__()
        self.l_size = linear_size
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p_dropout)
        self.w1 = nn.Linear(self.l_size, self.l_size)
        self.batch_norm1 = nn.BatchNorm1d(self.l_size)
        self.w2 = nn.Linear(self.l_size, self.l_size)
        self.batch_norm2 = nn.BatchNorm1d(self.l_size)

    def forward(self, x):
        y = self.w1(x)
        y = self.batch_norm1(y)
        y = self.relu(y)
        y = self.dropout(y)
        y = self.w2(y)
        y = self.batch_norm2(y)
        y = self.relu(y)
        y = self.dropout(y)
        return x + y


class LinearModel(nn.Module):
    def __init__(self, linear_size=1024, num_stage=2, p_dropout=0.5):
        super(LinearModel, self).__init__()
        self.linear_size = linear_size
        self.p_dropout = p_dropout
        self.num_stage = num_stage
        self.input_size = 17 * 2  # 17 joints x 2D coords
        self.output_size = 17 * 3  # 17 joints x 3D coords

        self.w1 = nn.Linear(self.input_size, self.linear_size)
        self.batch_norm1 = nn.BatchNorm1d(self.linear_size)
        self.linear_stages = nn.ModuleList([
            Linear(self.linear_size, self.p_dropout) for _ in range(num_stage)
        ])
        self.w2 = nn.Linear(self.linear_size, self.output_size)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(self.p_dropout)

    def forward(self, x):
        y = self.w1(x)
        y = self.batch_norm1(y)
        y = self.relu(y)
        y = self.dropout(y)
        for stage in self.linear_stages:
            y = stage(y)
        y = self.w2(y)
        return y


class Pose2Dto3D:
    """Converts MediaPipe 2D landmarks to 3D pose using the pretrained model."""
    
    def __init__(self, checkpoint_path):
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        self.model = LinearModel().to(self.device)
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()
        print("3D model loaded successfully")

    def mediapipe_to_h36m_17(self, landmarks, frame_width, frame_height):
        """
        Convert 33 MediaPipe landmarks to 17 Human3.6M joints.
        Returns a numpy array of shape (17, 2) with pixel coordinates.
        """
        # Compute virtual joints
        hip_center = np.array([
            (landmarks[23].x + landmarks[24].x) / 2 * frame_width,
            (landmarks[23].y + landmarks[24].y) / 2 * frame_height
        ])
        chest = np.array([
            (landmarks[11].x + landmarks[12].x) / 2 * frame_width,
            (landmarks[11].y + landmarks[12].y) / 2 * frame_height
        ])
        spine = (hip_center + chest) / 2
        mouth = np.array([
            (landmarks[9].x + landmarks[10].x) / 2 * frame_width,
            (landmarks[9].y + landmarks[10].y) / 2 * frame_height
        ])
        neck = (chest + mouth) / 2
        
        # Build 17-joint array in Human3.6M order
        # 0:Hip, 1:RHip, 2:RKnee, 3:RAnkle, 4:LHip, 5:LKnee, 6:LAnkle,
        # 7:Spine, 8:Chest, 9:Neck, 10:Head,
        # 11:LShoulder, 12:LElbow, 13:LWrist, 14:RShoulder, 15:RElbow, 16:RWrist
        joints_17 = np.array([
            hip_center,                                                          # 0: Hip (center)
            [landmarks[24].x * frame_width, landmarks[24].y * frame_height],    # 1: RHip
            [landmarks[26].x * frame_width, landmarks[26].y * frame_height],    # 2: RKnee
            [landmarks[28].x * frame_width, landmarks[28].y * frame_height],    # 3: RAnkle
            [landmarks[23].x * frame_width, landmarks[23].y * frame_height],    # 4: LHip
            [landmarks[25].x * frame_width, landmarks[25].y * frame_height],    # 5: LKnee
            [landmarks[27].x * frame_width, landmarks[27].y * frame_height],    # 6: LAnkle
            spine,                                                               # 7: Spine
            chest,                                                               # 8: Chest
            neck,                                                                # 9: Neck
            [landmarks[0].x * frame_width, landmarks[0].y * frame_height],      # 10: Head (nose)
            [landmarks[11].x * frame_width, landmarks[11].y * frame_height],    # 11: LShoulder
            [landmarks[13].x * frame_width, landmarks[13].y * frame_height],    # 12: LElbow
            [landmarks[15].x * frame_width, landmarks[15].y * frame_height],    # 13: LWrist
            [landmarks[12].x * frame_width, landmarks[12].y * frame_height],    # 14: RShoulder
            [landmarks[14].x * frame_width, landmarks[14].y * frame_height],    # 15: RElbow
            [landmarks[16].x * frame_width, landmarks[16].y * frame_height],    # 16: RWrist
        ])
        
        return joints_17

    def predict_3d(self, landmarks, frame_width, frame_height, apply_bone_transform=False):
        """
        Convert MediaPipe landmarks to 3D pose.
        
        Args:
            landmarks: MediaPipe pose landmarks
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            apply_bone_transform: If True, apply bone length normalization from CTransform
        
        Returns the full 17-joint 3D pose as numpy array (17, 3).
        """
        # Get 17 2D joints in pixel coordinates
        joints_2d = self.mediapipe_to_h36m_17(landmarks, frame_width, frame_height)
        
        # Center on hip
        hip = joints_2d[0].copy()
        joints_2d_centered = joints_2d - hip
        
        # Apply bone length normalization if enabled
        if apply_bone_transform:
            x_coords = joints_2d_centered[:, 0].tolist()
            y_coords = joints_2d_centered[:, 1].tolist()
            try:
                x_normalized, y_normalized = change_skele_length(x_coords, y_coords)
                joints_2d_centered = np.array(list(zip(x_normalized, y_normalized)))
            except Exception as e:
                # If transformation fails, use original coordinates
                pass
        
        # Flatten and convert to tensor
        input_2d = joints_2d_centered.flatten().reshape(1, -1).astype(np.float32)
        input_tensor = torch.tensor(input_2d).to(self.device)
        
        with torch.no_grad():
            output_3d = self.model(input_tensor)
        
        pose_3d = output_3d.cpu().numpy().reshape(17, 3)
        return pose_3d


def draw_body_landmarks(frame, pose_landmarks, mp_pose):
    """
    Draw only body landmarks, excluding face and hand finger points.
    """
    if pose_landmarks is None:
        return
    
    h, w, _ = frame.shape
    landmarks = pose_landmarks.landmark
    
    # Body landmark indices
    body_indices = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
    
    # Body connections
    body_connections = [
        (11, 12),  # Shoulders
        (11, 13),  # Left shoulder to left elbow
        (13, 15),  # Left elbow to left wrist
        (12, 14),  # Right shoulder to right elbow
        (14, 16),  # Right elbow to right wrist
        (11, 23),  # Left shoulder to left hip
        (12, 24)   # Right shoulder to right hip
    ]
    
    # Draw connections (lines)
    for start_idx, end_idx in body_connections:
        start = landmarks[start_idx]
        end = landmarks[end_idx]
        
        if start.visibility > 0.5 and end.visibility > 0.5:
            start_point = (int(start.x * w), int(start.y * h))
            end_point = (int(end.x * w), int(end.y * h))
            cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
    
    # Draw landmarks (circles)
    for idx in body_indices:
        landmark = landmarks[idx]
        if landmark.visibility > 0.5:
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)


def apply_savgol_smoothing(data_dict, window_length, polyorder):
    """
    Apply Savitzky-Golay filter to smooth motion capture data.
    Operates on all 3D coordinate columns in the data dictionary.
    
    Args:
        data_dict: Dict with lists of coordinates {col_name: [values, ...], ...}
        window_length: Window size for filter (must be odd, <= data length)
        polyorder: Polynomial order (1-3 recommended)
    
    Returns:
        Smoothed dictionary with same structure as input
    """
    smoothed = {}
    n_samples = len(next(iter(data_dict.values())))
    
    # Only apply filter if we have enough data points
    if n_samples < window_length:
        print(f"Warning: Only {n_samples} samples, need at least {window_length} for Savitzky-Golay filter.")
        print("Returning unsmoothed data.")
        return data_dict
    
    for col_name, values in data_dict.items():
        if col_name == 'Timestamp':
            smoothed[col_name] = values
        else:
            # Apply Savitzky-Golay filter to numeric columns
            try:
                smoothed[col_name] = savgol_filter(values, window_length, polyorder).tolist()
            except Exception as e:
                print(f"Warning: Could not smooth {col_name}, keeping original. Error: {e}")
                smoothed[col_name] = values
    
    return smoothed


def main():
    # Initialize MediaPipe Pose
    mp_pose = mp.solutions.pose
    
    # Data storage lists for 2D coordinates
    timestamps = []
    left_shoulder_2d_x, left_shoulder_2d_y = [], []
    right_shoulder_2d_x, right_shoulder_2d_y = [], []
    left_elbow_2d_x, left_elbow_2d_y = [], []
    right_elbow_2d_x, right_elbow_2d_y = [], []
    left_wrist_2d_x, left_wrist_2d_y = [], []
    right_wrist_2d_x, right_wrist_2d_y = [], []
    
    # Data storage lists for 3D coordinates
    left_shoulder_3d_x, left_shoulder_3d_y, left_shoulder_3d_z = [], [], []
    right_shoulder_3d_x, right_shoulder_3d_y, right_shoulder_3d_z = [], [], []
    left_elbow_3d_x, left_elbow_3d_y, left_elbow_3d_z = [], [], []
    right_elbow_3d_x, right_elbow_3d_y, right_elbow_3d_z = [], [], []
    left_wrist_3d_x, left_wrist_3d_y, left_wrist_3d_z = [], [], []
    right_wrist_3d_x, right_wrist_3d_y, right_wrist_3d_z = [], [], []

    # Initialize 2D-to-3D converter
    print("Loading 2D-to-3D model...")
    converter = Pose2Dto3D(MODEL_CHECKPOINT_PATH)

    # Open camera
    print(f"Opening camera at index {CAMERA_INDEX}...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print(f"Error: Could not open camera at index {CAMERA_INDEX}")
        print("Try changing CAMERA_INDEX to a different value (0, 1, 2, etc.)")
        return

    # Get frame dimensions
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened successfully. Resolution: {frame_width}x{frame_height}")
    print("Press 'q' to stop recording and save data.")
    print("Press 's' to start/pause recording.")

    # Initialize pose model
    pose = mp_pose.Pose(
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        model_complexity=1,
        smooth_landmarks= True
    )

    start_time = time.time()
    frame_count = 0
    is_recording = True

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera")
                break

            frame_count += 1

            # Skip frames based on PROCESS_EVERY_N_FRAMES
            if frame_count % PROCESS_EVERY_N_FRAMES != 0:
                continue

            # Check recording duration
            elapsed_time = time.time() - start_time
            if RECORDING_DURATION is not None and elapsed_time > RECORDING_DURATION:
                print(f"Recording duration of {RECORDING_DURATION}s reached.")
                break

            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False

            # Process frame with MediaPipe Pose
            results = pose.process(rgb_frame)

            # Convert back to BGR for visualization
            rgb_frame.flags.writeable = True
            frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

            if results.pose_landmarks and is_recording:
                landmarks = results.pose_landmarks.landmark

                current_time = time.time() - start_time
                timestamps.append(current_time)

                # ===== 2D Coordinates (in pixels) =====
                # Left Shoulder (index 11)
                left_shoulder_2d_x.append(landmarks[11].x * frame_width)
                left_shoulder_2d_y.append(landmarks[11].y * frame_height)

                # Right Shoulder (index 12)
                right_shoulder_2d_x.append(landmarks[12].x * frame_width)
                right_shoulder_2d_y.append(landmarks[12].y * frame_height)

                # Left Elbow (index 13)
                left_elbow_2d_x.append(landmarks[13].x * frame_width)
                left_elbow_2d_y.append(landmarks[13].y * frame_height)

                # Right Elbow (index 14)
                right_elbow_2d_x.append(landmarks[14].x * frame_width)
                right_elbow_2d_y.append(landmarks[14].y * frame_height)

                # Left Wrist (index 15)
                left_wrist_2d_x.append(landmarks[15].x * frame_width)
                left_wrist_2d_y.append(landmarks[15].y * frame_height)

                # Right Wrist (index 16)
                right_wrist_2d_x.append(landmarks[16].x * frame_width)
                right_wrist_2d_y.append(landmarks[16].y * frame_height)

                # ===== 3D Coordinates (from model) =====
                pose_3d = converter.predict_3d(landmarks, frame_width, frame_height, APPLY_BONE_TRANSFORM)
                
                # 3D indices: 11:LShoulder, 12:LElbow, 13:LWrist, 14:RShoulder, 15:RElbow, 16:RWrist
                left_shoulder_3d_x.append(pose_3d[11][0])
                left_shoulder_3d_y.append(pose_3d[11][1])
                left_shoulder_3d_z.append(pose_3d[11][2])
                
                right_shoulder_3d_x.append(pose_3d[14][0])
                right_shoulder_3d_y.append(pose_3d[14][1])
                right_shoulder_3d_z.append(pose_3d[14][2])
                
                left_elbow_3d_x.append(pose_3d[12][0])
                left_elbow_3d_y.append(pose_3d[12][1])
                left_elbow_3d_z.append(pose_3d[12][2])
                
                right_elbow_3d_x.append(pose_3d[15][0])
                right_elbow_3d_y.append(pose_3d[15][1])
                right_elbow_3d_z.append(pose_3d[15][2])
                
                left_wrist_3d_x.append(pose_3d[13][0])
                left_wrist_3d_y.append(pose_3d[13][1])
                left_wrist_3d_z.append(pose_3d[13][2])
                
                right_wrist_3d_x.append(pose_3d[16][0])
                right_wrist_3d_y.append(pose_3d[16][1])
                right_wrist_3d_z.append(pose_3d[16][2])

                # Draw only body landmarks
                draw_body_landmarks(frame, results.pose_landmarks, mp_pose)

            # Display information on frame
            status_text = "RECORDING" if is_recording else "PAUSED"
            status_color = (0, 255, 0) if is_recording else (0, 0, 255)
            cv2.putText(frame, f"Status: {status_text}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(frame, f"Time: {elapsed_time:.2f}s", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Data points: {len(timestamps)}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "2D + 3D Recording Active", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(frame, "Press 'q' to quit, 's' to pause/resume", (10, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Show frame
            if SHOW_VISUALIZATION:
                cv2.imshow('MediaPipe 2D to 3D Pose Estimation', frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Stopping recording...")
                break
            elif key == ord('s'):
                is_recording = not is_recording
                state = "resumed" if is_recording else "paused"
                print(f"Recording {state}")

    except KeyboardInterrupt:
        print("Recording interrupted by user")
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        pose.close()

    # Save data to Excel
    if len(timestamps) > 0:
        # Create output folder if it doesn't exist
        if not os.path.exists(OUTPUT_FOLDER):
            os.makedirs(OUTPUT_FOLDER)
            print(f"Created output folder: {OUTPUT_FOLDER}")
        
        # Generate filename with timestamp
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(OUTPUT_FOLDER, f"{OUTPUT_EXCEL_PREFIX}_{timestamp_str}.xlsx")
        
        print(f"Saving {len(timestamps)} data points to {output_file}...")
        
        # Prepare data dictionary
        data_dict = {
            'Timestamp': timestamps,
            # 2D coordinates
            'Left_Shoulder_2D_X': left_shoulder_2d_x,
            'Left_Shoulder_2D_Y': left_shoulder_2d_y,
            'Right_Shoulder_2D_X': right_shoulder_2d_x,
            'Right_Shoulder_2D_Y': right_shoulder_2d_y,
            'Left_Elbow_2D_X': left_elbow_2d_x,
            'Left_Elbow_2D_Y': left_elbow_2d_y,
            'Right_Elbow_2D_X': right_elbow_2d_x,
            'Right_Elbow_2D_Y': right_elbow_2d_y,
            'Left_Wrist_2D_X': left_wrist_2d_x,
            'Left_Wrist_2D_Y': left_wrist_2d_y,
            'Right_Wrist_2D_X': right_wrist_2d_x,
            'Right_Wrist_2D_Y': right_wrist_2d_y,
            # 3D coordinates
            'Left_Shoulder_3D_X': left_shoulder_3d_x,
            'Left_Shoulder_3D_Y': left_shoulder_3d_y,
            'Left_Shoulder_3D_Z': left_shoulder_3d_z,
            'Right_Shoulder_3D_X': right_shoulder_3d_x,
            'Right_Shoulder_3D_Y': right_shoulder_3d_y,
            'Right_Shoulder_3D_Z': right_shoulder_3d_z,
            'Left_Elbow_3D_X': left_elbow_3d_x,
            'Left_Elbow_3D_Y': left_elbow_3d_y,
            'Left_Elbow_3D_Z': left_elbow_3d_z,
            'Right_Elbow_3D_X': right_elbow_3d_x,
            'Right_Elbow_3D_Y': right_elbow_3d_y,
            'Right_Elbow_3D_Z': right_elbow_3d_z,
            'Left_Wrist_3D_X': left_wrist_3d_x,
            'Left_Wrist_3D_Y': left_wrist_3d_y,
            'Left_Wrist_3D_Z': left_wrist_3d_z,
            'Right_Wrist_3D_X': right_wrist_3d_x,
            'Right_Wrist_3D_Y': right_wrist_3d_y,
            'Right_Wrist_3D_Z': right_wrist_3d_z,
        }
        
        # Apply Savitzky-Golay smoothing if enabled
        if ENABLE_SMOOTHING and len(timestamps) >= SAVGOL_WINDOW:
            print(f"Applying Savitzky-Golay smoothing (window={SAVGOL_WINDOW}, polyorder={SAVGOL_POLYORDER})...")
            data_dict = apply_savgol_smoothing(data_dict, SAVGOL_WINDOW, SAVGOL_POLYORDER)
        
        # Create DataFrame with all data
        df = pd.DataFrame(data_dict)
        df['Frame_Width'] = [frame_width] * len(timestamps)
        df['Frame_Height'] = [frame_height] * len(timestamps)

        # Save with multiple sheets
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='All_Data', index=False)
            
            # 2D only sheet
            df_2d = df[['Timestamp', 
                       'Left_Shoulder_2D_X', 'Left_Shoulder_2D_Y',
                       'Right_Shoulder_2D_X', 'Right_Shoulder_2D_Y',
                       'Left_Elbow_2D_X', 'Left_Elbow_2D_Y',
                       'Right_Elbow_2D_X', 'Right_Elbow_2D_Y',
                       'Left_Wrist_2D_X', 'Left_Wrist_2D_Y',
                       'Right_Wrist_2D_X', 'Right_Wrist_2D_Y']]
            df_2d.to_excel(writer, sheet_name='2D_Coordinates', index=False)
            
            # 3D only sheet
            df_3d = df[['Timestamp',
                       'Left_Shoulder_3D_X', 'Left_Shoulder_3D_Y', 'Left_Shoulder_3D_Z',
                       'Right_Shoulder_3D_X', 'Right_Shoulder_3D_Y', 'Right_Shoulder_3D_Z',
                       'Left_Elbow_3D_X', 'Left_Elbow_3D_Y', 'Left_Elbow_3D_Z',
                       'Right_Elbow_3D_X', 'Right_Elbow_3D_Y', 'Right_Elbow_3D_Z',
                       'Left_Wrist_3D_X', 'Left_Wrist_3D_Y', 'Left_Wrist_3D_Z',
                       'Right_Wrist_3D_X', 'Right_Wrist_3D_Y', 'Right_Wrist_3D_Z']]
            df_3d.to_excel(writer, sheet_name='3D_Coordinates', index=False)
        
        print(f"Data saved successfully to {output_file}")
        print("Excel sheets created:")
        print("  - All_Data: Complete 2D and 3D coordinates")
        print("  - 2D_Coordinates: MediaPipe 2D pixel coordinates")
        print("  - 3D_Coordinates: Model-predicted 3D coordinates")
        print(f"Total recording time: {timestamps[-1]:.2f} seconds")
    else:
        print("No data recorded. Excel file not created.")


if __name__ == "__main__":
    main()
