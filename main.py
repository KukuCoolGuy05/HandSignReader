import cv2
from ultralytics import YOLO
import numpy as np

class RPSDetector:
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)
        self.class_names = ['rock', 'paper', 'scissors']
        
    def detect_from_webcam(self):
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        print("Starting webcam detection...\nPress 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Could not read frame")
                break
            results = self.model(frame, verbose=False)
            annotated_frame = results[0].plot()
            
            cv2.putText(annotated_frame, "Press 'q' to quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Rock Paper Scissors Detector', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam closed")
    
    def detect_from_image(self, image_path):
        img = cv2.imread(image_path)
        
        if img is None:
            print(f"Error: Could not read image at {image_path}")
            return
        results = self.model(img)
        annotated_img = results[0].plot()
        
        cv2.imshow('Detection Result', annotated_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def main():
    detector = RPSDetector('yolov8n.pt')
    print("\n=== Rock Paper Scissors Detector ===")
    detector.detect_from_webcam()

if __name__ == "__main__":
    main()