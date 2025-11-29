from ultralytics import YOLO
import cv2
import os

# Paths
MODEL_PATH = "models/best.pt"
IMAGE_DIR = "data/test_images"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load YOLOv8 model
model = YOLO(MODEL_PATH)

# Run detection on all images in folder
for img_file in os.listdir(IMAGE_DIR):
    if img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
        img_path = os.path.join(IMAGE_DIR, img_file)
        
        # Inference
        results = model(img_path, imgsz=768, conf=0.25)
        
          # Get the annotated image from results
        annotated_frame = results[0].plot()  # returns numpy array

        # Save the image properly
        save_path = os.path.join(OUTPUT_DIR, img_file)
        cv2.imwrite(save_path, cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR))

        print(f"Saved detection result: {save_path}")
