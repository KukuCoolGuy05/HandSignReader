import cv2
from ultralytics import YOLO
import numpy as np
import time
from collections import deque, Counter

#ASL class labels (A-Z + space + common gestures)
ASL_CLASSES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'nothing', 'space'
]

#Colors (BGR)
COLOR_BG       = (15, 15, 20)
COLOR_BOX      = (0, 220, 120)
COLOR_TEXT     = (255, 255, 255)
COLOR_ACCENT   = (0, 180, 255)
COLOR_WORD_BG  = (25, 25, 35)
COLOR_LETTER   = (80, 255, 160)
COLOR_SENTENCE = (255, 220, 80)


class ASLDetector:
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.15):
        print(f"[ASL] Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.current_word   = "" #word being spelled
        self.sentence       = [] #list of completed words
        self.letter_buffer  = deque(maxlen=12) #last N predictions for smoothing
        self.last_confirmed = "" # last letter that was committed
        self.confirm_start  = None
        self.hold_seconds   = 1.2
        self.last_label     = ""

        #UI/display
        self.ui_bar_h       = 120
        self.font           = cv2.FONT_HERSHEY_DUPLEX
        self.font_sm        = cv2.FONT_HERSHEY_SIMPLEX

    def _run_inference(self, frame):
        results = self.model(frame, verbose=False, conf=self.conf_threshold)
        detections = []
        for r in results:
            for box in r.boxes:
                conf  = float(box.conf[0])
                cls   = int(box.cls[0])
                label = ASL_CLASSES[cls] if cls < len(ASL_CLASSES) else str(cls)
                xyxy  = box.xyxy[0].cpu().numpy().astype(int)
                detections.append((label, conf, xyxy))
        return detections

    def _process_label(self, label):
        now = time.time()
        if label == 'nothing' or label == '':
            self.confirm_start = None
            self.last_label = ''
            return
        if label != self.last_label:
            self.last_label    = label
            self.confirm_start = now
            return
        if self.confirm_start and (now - self.confirm_start) >= self.hold_seconds:
            self._commit(label)
            self.confirm_start = None

    def _commit(self, label):
        if label == self.last_confirmed:
            return
        self.last_confirmed = label
        if label == 'space':
            if self.current_word:
                self.sentence.append(self.current_word)
                self.current_word = ""
        elif label == 'del':
            if self.current_word:
                self.current_word = self.current_word[:-1]
            elif self.sentence:
                self.sentence.pop()
        else:
            self.current_word += label

    def _draw_detection_box(self, frame, label, conf, xyxy):
        x1, y1, x2, y2 = xyxy
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, 2)
        txt = f"{label}  {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(txt, self.font, 0.75, 2)
        cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 10, y1), COLOR_BOX, -1)
        cv2.putText(frame, txt, (x1 + 5, y1 - 6), self.font, 0.75, (0, 0, 0), 2)

    def _draw_hold_bar(self, frame, label, w):
        if self.confirm_start is None or label in ('nothing', ''):
            return
        elapsed  = time.time() - self.confirm_start
        progress = min(elapsed / self.hold_seconds, 1.0)
        bar_w    = int((w - 40) * progress)
        bar_y    = frame.shape[0] - self.ui_bar_h - 12
        cv2.rectangle(frame, (20, bar_y), (w - 20, bar_y + 8), (50, 50, 60), -1)
        cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + 8), COLOR_ACCENT, -1)

    def _draw_ui_bar(self, frame, top_label, conf):
        h, w = frame.shape[:2]
        bar_y = h - self.ui_bar_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, bar_y), (w, h), COLOR_WORD_BG, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.line(frame, (0, bar_y), (w, bar_y), COLOR_BOX, 1)

        letter_disp = top_label if top_label not in ('nothing', '') else '_'
        cv2.putText(frame, letter_disp, (20, bar_y + 70),
                    cv2.FONT_HERSHEY_DUPLEX, 2.5, COLOR_LETTER, 3)

        word_x = 130
        cv2.putText(frame, "Word:", (word_x, bar_y + 28),
                    self.font_sm, 0.5, COLOR_ACCENT, 1)
        word_show = self.current_word if self.current_word else "..."
        cv2.putText(frame, word_show, (word_x, bar_y + 70),
                    self.font, 1.0, COLOR_TEXT, 2)

        sentence_str = " ".join(self.sentence)
        max_chars = (w - word_x - 250) // 11
        if len(sentence_str) > max_chars:
            sentence_str = "…" + sentence_str[-(max_chars - 1):]
        cv2.putText(frame, "Sentence:", (w - 320, bar_y + 28),
                    self.font_sm, 0.5, COLOR_ACCENT, 1)
        cv2.putText(frame, sentence_str, (w - 320, bar_y + 70),
                    self.font_sm, 0.9, COLOR_SENTENCE, 2)
        if top_label not in ('nothing', '') and conf > 0:
            badge = f"{conf:.0%}"
            cv2.putText(frame, badge, (20, bar_y + 105),
                        self.font_sm, 0.55, COLOR_ACCENT, 1)
        self._draw_hold_bar(frame, top_label, w)

    def _draw_help_overlay(self, frame):
        lines = [
            "Hold letter to confirm",
            "'space' = end word",
            "'del' = backspace",
            "Q = quit  |  C = clear",
        ]
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (10, 22 + i * 20),
                        self.font_sm, 0.48, (160, 160, 160), 1)

    def detect_from_webcam(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ASL] Error: Could not open webcam")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("[ASL] Webcam open. Press Q to quit, C to clear sentence.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            detections = self._run_inference(frame)

            top_label, top_conf = '', 0.0
            if detections:
                detections.sort(key=lambda x: x[1], reverse=True)
                top_label, top_conf, _ = detections[0]

            #draw all bounding boxes
            for label, conf, xyxy in detections:
                self._draw_detection_box(frame, label, conf, xyxy)

            #update letter-commit state
            self._process_label(top_label)

            #UI
            self._draw_ui_bar(frame, top_label, top_conf)
            self._draw_help_overlay(frame)
            cv2.imshow('ASL Translator', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.current_word  = ""
                self.sentence      = []
                self.last_confirmed = ""
                print("[ASL] Cleared.")

        cap.release()
        cv2.destroyAllWindows()
        full = " ".join(self.sentence)
        if self.current_word:
            full += (" " if full else "") + self.current_word
        print(f"\n[ASL] Final translation: {full if full else '(nothing)'}")

if __name__ == "__main__":
    import sys
    model_path = sys.argv[1] if len(sys.argv) > 1 else 'yolov8n.pt'
    print("=" * 50)
    print("  ASL Hand-Sign → Word Translator")
    print("=" * 50)
    detector = ASLDetector(model_path=model_path)
    detector.detect_from_webcam()