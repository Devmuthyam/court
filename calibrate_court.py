import cv2
import sys

# --- CONFIGURATION ---
VIDEO_PATH = "input_rally.mp4"
# We force the display window to be small enough to see
DISPLAY_HEIGHT = 720 

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        # 1. Retrieve the scaling factor
        scale = params['scale']
        
        # 2. Convert "Click Coordinates" -> "Real Video Coordinates"
        real_x = int(x / scale)
        real_y = int(y / scale)
        
        print(f"Clicked Screen: ({x}, {y}) -> Real Video: ({real_x}, {real_y})")
        
        # Draw on the display image (visual feedback)
        img_display = params['img_display']
        cv2.circle(img_display, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow('Calibrate Court', img_display)
        
        # Save the REAL point
        params['points'].append((real_x, real_y))
        
        # If we have 2 points, draw the rectangle
        if len(params['points']) >= 2:
             # We need to scale the real points back down to draw the preview box
             p1 = params['points'][0]
             p2 = params['points'][1]
             
             x1_disp = int(p1[0] * scale)
             y1_disp = int(p1[1] * scale)
             x2_disp = int(p2[0] * scale)
             y2_disp = int(p2[1] * scale)
             
             temp_img = img_display.copy()
             cv2.rectangle(temp_img, (x1_disp, y1_disp), (x2_disp, y2_disp), (0, 255, 255), 2)
             cv2.imshow('Calibrate Court', temp_img)

def main():
    print(f"Opening {VIDEO_PATH}...")
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Could not open video.")
        sys.exit(1)

    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        sys.exit(1)

    # --- SCALING LOGIC ---
    height, width = frame.shape[:2]
    scale_factor = DISPLAY_HEIGHT / height
    new_width = int(width * scale_factor)
    new_height = int(height * scale_factor)

    print(f"Original Resolution: {width}x{height}")
    print(f"Display Resolution:  {new_width}x{new_height} (Scale: {scale_factor:.2f})")

    # Resize the frame for display ONLY
    frame_resized = cv2.resize(frame, (new_width, new_height))

    window_name = 'Calibrate Court'
    cv2.namedWindow(window_name)
    
    # Pass both the resized image AND the scale factor to the mouse listener
    data = {
        'img_display': frame_resized.copy(), 
        'points': [],
        'scale': scale_factor
    }
    
    cv2.setMouseCallback(window_name, click_event, data)

    print("\n--- INSTRUCTIONS ---")
    print("1. The window is scaled down so you can see the full court.")
    print("2. Click the Top-Left of the Yellow/Blue court area.")
    print("3. Click the Bottom-Right of the Yellow/Blue court area.")
    print("4. Press Spacebar to FINISH.")
    print("--------------------\n")

    cv2.imshow(window_name, frame_resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    points = data['points']
    if not points:
        print("No points selected.")
        return

    # Calculate bounds based on REAL coordinates
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    
    roi_left = min(xs)
    roi_top = min(ys)
    roi_right = max(xs)
    roi_bottom = max(ys)
    
    roi_width = roi_right - roi_left
    roi_height = roi_bottom - roi_top

    print("\n" + "="*40)
    print("      CALIBRATION SUCCESSFUL")
    print("="*40)
    print("Copy these exact lines into main_pipeline.py:")
    print("-" * 30)
    print(f"ROI_LEFT = {roi_left}")
    print(f"ROI_TOP = {roi_top}")
    print(f"ROI_WIDTH = {roi_width}")
    print(f"ROI_HEIGHT = {roi_height}")
    print("-" * 30)

if __name__ == "__main__":
    main()