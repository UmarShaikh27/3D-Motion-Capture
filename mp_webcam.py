"""
MediaPipe 2D Pose Estimation Script
Records shoulder, elbow, and wrist coordinates to an Excel file.
Uses DroidCam as the webcam source.
"""

import cv2
import mediapipe as mp
import pandas as pd
import time
import os
from datetime import datetime

# ============ CONFIGURATION VARIABLES ============
# Camera index for DroidCam (usually 0 or 1, adjust if needed)
CAMERA_INDEX = 1

# Output folder for saving files
OUTPUT_FOLDER = "output"

# Output Excel file prefix (timestamp will be added automatically)
OUTPUT_EXCEL_PREFIX = "pose_coordinates"

# Recording duration in seconds (set to None for manual stop with 'q' key)
RECORDING_DURATION = None

# Frame rate for processing (lower = less data points)
PROCESS_EVERY_N_FRAMES = 1

# Show visualization window
SHOW_VISUALIZATION = True

# MediaPipe detection confidence thresholds
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
# ================================================


def draw_body_landmarks(frame, pose_landmarks, mp_pose):
    """
    Draw only body landmarks, excluding face and hand finger points.
    Body landmarks: 11-28 (shoulders, elbows, wrists, hips, knees, ankles, heels, toes)
    Excluded: 0-10 (face), 17-22 (hand fingers - but we keep wrists 15-16)
    """
    if pose_landmarks is None:
        return
    
    h, w, _ = frame.shape
    landmarks = pose_landmarks.landmark
    
    # Body landmark indices (excluding face 0-10 and hand details)
    # 11-12: Shoulders, 13-14: Elbows, 15-16: Wrists
    # 23-24: Hips, 25-26: Knees, 27-28: Ankles, 29-32: Feet
    body_indices = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
    
    # Body connections (pairs of landmark indices to draw lines between)
    body_connections = [
        (11, 12),  # Shoulders
        (11, 13),  # Left shoulder to left elbow
        (13, 15),  # Left elbow to left wrist
        (12, 14),  # Right shoulder to right elbow
        (14, 16),  # Right elbow to right wrist
        (11, 23),  # Left shoulder to left hip
        (12, 24) # Right shoulder to right hip
    ]
    
    # Draw connections (lines)
    for start_idx, end_idx in body_connections:
        start = landmarks[start_idx]
        end = landmarks[end_idx]
        
        # Only draw if both landmarks are visible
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


def main():
    # Initialize MediaPipe Pose
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    # Data storage lists
    timestamps = []
    left_shoulder_x, left_shoulder_y = [], []
    right_shoulder_x, right_shoulder_y = [], []
    left_elbow_x, left_elbow_y = [], []
    right_elbow_x, right_elbow_y = [], []
    left_wrist_x, left_wrist_y = [], []
    right_wrist_x, right_wrist_y = [], []

    # Open camera
    print(f"Opening camera at index {CAMERA_INDEX}...")
    # cap = cv2.VideoCapture("https://10.20.1.58:4747/")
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
        model_complexity=1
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

                # Get landmark indices for the joints we want
                # MediaPipe landmark indices:
                # 11: Left Shoulder, 12: Right Shoulder
                # 13: Left Elbow, 14: Right Elbow
                # 15: Left Wrist, 16: Right Wrist

                current_time = time.time() - start_time
                timestamps.append(current_time)

                # Left Shoulder (index 11)
                left_shoulder_x.append(landmarks[11].x * frame_width)
                left_shoulder_y.append(landmarks[11].y * frame_height)

                # Right Shoulder (index 12)
                right_shoulder_x.append(landmarks[12].x * frame_width)
                right_shoulder_y.append(landmarks[12].y * frame_height)

                # Left Elbow (index 13)
                left_elbow_x.append(landmarks[13].x * frame_width)
                left_elbow_y.append(landmarks[13].y * frame_height)

                # Right Elbow (index 14)
                right_elbow_x.append(landmarks[14].x * frame_width)
                right_elbow_y.append(landmarks[14].y * frame_height)

                # Left Wrist (index 15)
                left_wrist_x.append(landmarks[15].x * frame_width)
                left_wrist_y.append(landmarks[15].y * frame_height)

                # Right Wrist (index 16)
                right_wrist_x.append(landmarks[16].x * frame_width)
                right_wrist_y.append(landmarks[16].y * frame_height)

                # Draw only body landmarks (excluding face and fingers)
                draw_body_landmarks(frame, results.pose_landmarks, mp_pose)

            # Display information on frame
            status_text = "RECORDING" if is_recording else "PAUSED"
            cv2.putText(frame, f"Status: {status_text}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Time: {elapsed_time:.2f}s", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Data points: {len(timestamps)}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'q' to quit, 's' to pause/resume", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Show frame
            if SHOW_VISUALIZATION:
                cv2.imshow('MediaPipe Pose Estimation', frame)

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
        
        df = pd.DataFrame({
            'Timestamp': timestamps,
            'Left_Shoulder_X': left_shoulder_x,
            'Left_Shoulder_Y': left_shoulder_y,
            'Right_Shoulder_X': right_shoulder_x,
            'Right_Shoulder_Y': right_shoulder_y,
            'Left_Elbow_X': left_elbow_x,
            'Left_Elbow_Y': left_elbow_y,
            'Right_Elbow_X': right_elbow_x,
            'Right_Elbow_Y': right_elbow_y,
            'Left_Wrist_X': left_wrist_x,
            'Left_Wrist_Y': left_wrist_y,
            'Right_Wrist_X': right_wrist_x,
            'Right_Wrist_Y': right_wrist_y,
            'Frame_Width': [frame_width] * len(timestamps),
            'Frame_Height': [frame_height] * len(timestamps)
        })

        df.to_excel(output_file, index=False)
        print(f"Data saved successfully to {output_file}")
        print(f"Total recording time: {timestamps[-1]:.2f} seconds")
    else:
        print("No data recorded. Excel file not created.")


if __name__ == "__main__":
    main()
