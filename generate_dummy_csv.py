import os
import csv

# --- Configuration ---
# This points to where your extracted frames are living
# Ensure this matches the OUTPUT_ROOT from your extract_frames.py
IMAGE_DIR = 'dataset_raw/images/match_01/rally_01'
CSV_PATH = 'dataset_raw/master_labels.csv'

def generate_csv():
    # 1. Verification
    if not os.path.exists(IMAGE_DIR):
        print(f"Error: Directory '{IMAGE_DIR}' not found.")
        print("Run 'extract_frames.py' first to generate the images.")
        return

    # 2. Scan Directory
    # We filter for .png files to avoid indexing system files
    files = sorted([f for f in os.listdir(IMAGE_DIR) if f.endswith('.png')])
    
    if not files:
        print("Error: No .png images found in the directory.")
        return
        
    print(f"Found {len(files)} images. Generating dummy CSV...")

    # 3. Write CSV
    with open(CSV_PATH, 'w', newline='') as csvfile:
        fieldnames = ['image_path', 'visibility', 'x', 'y']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for filename in files:
            # The 'dataset.py' loader expects relative paths like:
            # "images/match_01/rally_01/0000.png"
            rel_path = f"images/match_01/rally_01/{filename}"
            
            # Write Dummy Label:
            # Visibility = 0 (Ball not present)
            # x, y = 0, 0
            writer.writerow({
                'image_path': rel_path,
                'visibility': 0,
                'x': 0,
                'y': 0
            })

    print(f"Success! Created {CSV_PATH}")
    print("You can now run 'python3 training/train.py'")

if __name__ == "__main__":
    generate_csv()