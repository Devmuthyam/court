import cv2
import numpy as np
import onnxruntime as ort
import os

# --- CONFIG ---
VIDEO_PATH = "input_rally.mp4"
MODEL_PATH = "models/weights/tracknet.onnx"
INPUT_WIDTH = 512
INPUT_HEIGHT = 288

def preprocess(frame):
    # 1. Resize to model dimensions
    resized = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))
    
    # 2. Convert to Grayscale (3 channels -> 1 channel)
    # This fixes the "Got 9, Expected 3" error
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    
    # 3. Normalize 0-1 and add Batch Dimension
    img = gray.astype(np.float32) / 255.0
    
    # Shape becomes (H, W) -> (1, H, W) (1 Channel)
    img = np.expand_dims(img, axis=0) 
    
    # Add Batch Dimension -> (1, 1, H, W)
    img = np.expand_dims(img, axis=0)
    return img

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"Error: {VIDEO_PATH} not found")
        return

    print("Loading ONNX Model (CPU Mode)...")
    # Force CPU to avoid architecture warnings
    session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Processing {total_frames} frames...")

    frame_count = 0
    frames_buffer = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Process: RGB -> Gray -> Normalized
        processed_frame = preprocess(frame) # Shape (1, 1, 288, 512)
        
        # Buffer 3 Frames
        if len(frames_buffer) < 3:
            frames_buffer.append(processed_frame)
        else:
            frames_buffer.pop(0)
            frames_buffer.append(processed_frame)
            
        # Once we have 3 frames
        if len(frames_buffer) == 3:
            # Stack 3 Grayscale frames -> (1, 3, 288, 512)
            input_tensor = np.concatenate(frames_buffer, axis=1)
            
            # Run Inference
            outputs = session.run(None, {input_name: input_tensor})
            heatmap = outputs[0] 
            
            # Find Max Confidence
            heatmap = heatmap.squeeze()
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(heatmap)
            
            # Draw if confidence is high
            if max_val > 0.5:
                # Map coordinates back to Video Size
                orig_h, orig_w = frame.shape[:2]
                x_scale = orig_w / INPUT_WIDTH
                y_scale = orig_h / INPUT_HEIGHT
                
                real_x = int(max_loc[0] * x_scale)
                real_y = int(max_loc[1] * y_scale)
                
                # Draw Red Dot
                cv2.circle(frame, (real_x, real_y), 15, (0, 0, 255), -1)
                print(f"Frame {frame_count}: Ball @ {real_x},{real_y} (Conf: {max_val:.2f})")
            
            # Resize for viewing
            display_frame = cv2.resize(frame, (720, 1280))
            cv2.imshow("TrackNet Diagnostic", display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()