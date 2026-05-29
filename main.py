import os
import sys
import time
from collections import deque, Counter

import cv2
import numpy as np
from ultralytics import YOLO

# ──────────────────────────────────────────────────────────────────────────────
#  ASL Hand-Sign  →  Word Translator
#  Detection runs on a YOLOv8 model trained on A-Z + del/nothing/space.
#  Class names are read from the model itself (model.names), so this list is
#  only a fallback if the loaded model has no embedded names.
# ──────────────────────────────────────────────────────────────────────────────
ASL_CLASSES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'nothing', 'space'
]

DEFAULT_MODEL = 'runs/detect/asl_detector/weights/best.pt'

# ──────────────────────────────────────────────────────────────────────────────
#  Midnight Violet palette  (all values are BGR for OpenCV)
# ──────────────────────────────────────────────────────────────────────────────
C_BG        = ( 23,  17,  15)   # deep charcoal-navy  #0F1117
C_PANEL     = ( 38,  30,  26)   # raised panel        #1A1E26
C_PANEL_HI  = ( 56,  44,  38)   # lighter panel edge
C_VIOLET    = (255,  92, 124)   # primary accent      #7C5CFF
C_TEAL      = (191, 212,  45)   # secondary accent    #2DD4BF
C_MINT      = (160, 255,  80)   # live-letter glow
C_TEXT      = (249, 245, 241)   # near-white          #F1F5F9
C_MUTED     = (184, 163, 148)   # muted slate         #94A3B8
C_AMBER     = ( 36, 191, 251)   # sentence / commit   #FBBF24
C_TRACK     = ( 60,  52,  48)   # inactive ring/track


# ──────────────────────────────────────────────────────────────────────────────
#  Lightweight drawing helpers (rounded panels, glass blur, eased animation)
# ──────────────────────────────────────────────────────────────────────────────
def fill_rounded(img, x1, y1, x2, y2, r, color):
    """Filled rectangle with rounded corners."""
    r = max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                   (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def stroke_rounded(img, x1, y1, x2, y2, r, color, t=1):
    """Rounded-rectangle outline."""
    r = max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, t, cv2.LINE_AA)


def glass_panel(frame, x1, y1, x2, y2, r=18, fill=C_PANEL, alpha=0.82,
                border=C_PANEL_HI, border_t=1):
    """Translucent rounded panel blended over the frame, with a crisp edge."""
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1] - 1, x2), min(frame.shape[0] - 1, y2)
    overlay = frame.copy()
    fill_rounded(overlay, x1, y1, x2, y2, r, fill)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    if border is not None:
        stroke_rounded(frame, x1, y1, x2, y2, r, border, border_t)


def lerp(a, b, t):
    return a + (b - a) * t


def text(img, s, org, scale, color, t=1, font=cv2.FONT_HERSHEY_DUPLEX):
    cv2.putText(img, s, org, font, scale, color, t, cv2.LINE_AA)


def text_size(s, scale, t=1, font=cv2.FONT_HERSHEY_DUPLEX):
    (w, h), _ = cv2.getTextSize(s, font, scale, t)
    return w, h


# ──────────────────────────────────────────────────────────────────────────────
class ASLDetector:
    def __init__(self, model_path=DEFAULT_MODEL, conf_threshold=0.55):
        print(f"[ASL] Loading model: {model_path}")
        self.model = YOLO(model_path)
        # Prefer the class names baked into the trained weights.
        names = getattr(self.model, 'names', None)
        if isinstance(names, dict):
            self.class_names = [names[i] for i in sorted(names)]
        elif isinstance(names, (list, tuple)) and len(names):
            self.class_names = list(names)
        else:
            self.class_names = ASL_CLASSES

        # ── detection / robustness tuning ──────────────────────────────────
        self.conf_threshold = conf_threshold   # discard weak boxes (was 0.15!)
        self.max_box_frac   = 0.80              # ignore boxes covering >80% of frame
        self.vote_window    = 8                 # frames of temporal voting
        self.vote_ratio     = 0.6               # label must own >=60% of the window

        # ── sentence building state ────────────────────────────────────────
        self.current_word   = ""
        self.sentence        = []
        self.label_buffer    = deque(maxlen=self.vote_window)
        self.last_confirmed  = ""
        self.confirm_start   = None
        self.hold_seconds    = 1.2
        self.stable_label    = ""

        # ── animation / UI state ───────────────────────────────────────────
        self.letter_scale    = 0.0   # eased scale-in of the live letter
        self.shown_label     = ""
        self.commit_pulse    = 0.0   # 0..1 flash when a letter commits
        self.fps             = 0.0
        self._last_t         = time.time()

    # ── inference ──────────────────────────────────────────────────────────
    def _run_inference(self, frame):
        results = self.model(frame, verbose=False, conf=self.conf_threshold)
        h, w = frame.shape[:2]
        frame_area = float(h * w)
        detections = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                cls  = int(box.cls[0])
                label = self.class_names[cls] if cls < len(self.class_names) else str(cls)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                # Box-size gate: a hand rarely fills the whole frame, but a face
                # or torso false-positive usually does. Reject implausible boxes.
                if ((x2 - x1) * (y2 - y1)) / frame_area > self.max_box_frac:
                    continue
                detections.append((label, conf, (x1, y1, x2, y2)))
        return detections

    def _vote(self, top_label):
        """Temporal majority vote — a label must dominate the recent window
        before it is treated as the active sign. Kills single-frame flicker."""
        self.label_buffer.append(top_label or 'nothing')
        if not self.label_buffer:
            return ''
        label, count = Counter(self.label_buffer).most_common(1)[0]
        if label == 'nothing':
            return ''
        if count / len(self.label_buffer) >= self.vote_ratio:
            return label
        return ''

    # ── letter commit logic (hold-to-confirm) ───────────────────────────────
    def _process_label(self, label):
        now = time.time()
        if label in ('nothing', ''):
            self.confirm_start = None
            self.stable_label  = ''
            return
        if label != self.stable_label:
            self.stable_label  = label
            self.confirm_start = now
            return
        if self.confirm_start and (now - self.confirm_start) >= self.hold_seconds:
            self._commit(label)
            self.confirm_start = None

    def _commit(self, label):
        if label == self.last_confirmed:
            return
        self.last_confirmed = label
        self.commit_pulse   = 1.0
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

    # ── per-frame animation easing ───────────────────────────────────────────
    def _tick_anim(self, dt, active_label):
        target = 1.0 if active_label not in ('nothing', '') else 0.0
        if active_label != self.shown_label and target > 0:
            self.letter_scale = 0.0           # restart the pop animation
            self.shown_label  = active_label
        if target == 0:
            self.shown_label = ''
        # critically-damped-ish easing, frame-rate independent
        k = min(1.0, dt * 12.0)
        self.letter_scale = lerp(self.letter_scale, target, k)
        self.commit_pulse = max(0.0, self.commit_pulse - dt * 2.2)

    # ── detection boxes ──────────────────────────────────────────────────────
    def _draw_detection_box(self, frame, label, conf, xyxy, primary=False):
        x1, y1, x2, y2 = xyxy
        color = C_VIOLET if primary else C_TEAL
        # corner-accent box: short L-shaped strokes at each corner
        L = max(14, int((x2 - x1) * 0.18))
        t = 3 if primary else 2
        for (cx, cy, dx, dy) in (
            (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
        ):
            cv2.line(frame, (cx, cy), (cx + dx * L, cy), color, t, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + dy * L), color, t, cv2.LINE_AA)
        if primary:
            stroke_rounded(frame, x1, y1, x2, y2, 10, C_VIOLET, 1)
            tag = f"{label}  {conf:.0%}"
            tw, th = text_size(tag, 0.6, 1)
            glass_panel(frame, x1, y1 - th - 14, x1 + tw + 18, y1 - 2,
                        r=8, fill=C_VIOLET, alpha=0.9, border=None)
            text(frame, tag, (x1 + 9, y1 - 9), 0.6, C_BG, 1)

    # ── top status bar ───────────────────────────────────────────────────────
    def _draw_topbar(self, frame, conf):
        w = frame.shape[1]
        glass_panel(frame, 16, 14, 300, 58, r=14, alpha=0.78)
        # live indicator dot (pulses subtly)
        pulse = 0.5 + 0.5 * abs(np.sin(time.time() * 2.2))
        dot = tuple(int(lerp(C_TRACK[i], C_MINT[i], pulse)) for i in range(3))
        cv2.circle(frame, (38, 36), 6, dot, -1, cv2.LINE_AA)
        text(frame, "ASL Translator", (54, 42), 0.62, C_TEXT, 1)

        # right-side chips: confidence + FPS
        chip = f"{conf:.0%}" if conf > 0 else "--"
        glass_panel(frame, w - 230, 14, w - 16, 58, r=14, alpha=0.78)
        text(frame, "CONF", (w - 214, 33), 0.42, C_MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
        text(frame, chip, (w - 214, 52), 0.6, C_TEAL, 1)
        text(frame, "FPS", (w - 120, 33), 0.42, C_MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
        text(frame, f"{self.fps:4.0f}", (w - 120, 52), 0.6, C_VIOLET, 1)

    # ── hold-to-confirm progress ring around the live letter ──────────────────
    def _draw_letter_ring(self, frame, cx, cy, R, label):
        # base track
        cv2.circle(frame, (cx, cy), R, C_TRACK, 3, cv2.LINE_AA)
        # commit flash: expanding amber ring
        if self.commit_pulse > 0:
            rr = int(R + (1 - self.commit_pulse) * 26)
            col = tuple(int(lerp(C_BG[i], C_AMBER[i], self.commit_pulse)) for i in range(3))
            cv2.circle(frame, (cx, cy), rr, col, 2, cv2.LINE_AA)
        # progress arc
        if self.confirm_start and label not in ('nothing', ''):
            progress = min((time.time() - self.confirm_start) / self.hold_seconds, 1.0)
            cv2.ellipse(frame, (cx, cy), (R, R), -90, 0, int(360 * progress),
                        C_VIOLET, 4, cv2.LINE_AA)
        # the letter itself, scaled-in
        disp = label if label not in ('nothing', '') else '_'
        scale = lerp(1.4, 2.2, self.letter_scale) if disp != '_' else 1.6
        col = C_MINT if disp != '_' else C_MUTED
        tw, th = text_size(disp, scale, 3)
        text(frame, disp, (cx - tw // 2, cy + th // 2), scale, col, 3)

    # ── bottom panel: live letter + word + sentence ───────────────────────────
    def _draw_panel(self, frame, label, conf):
        h, w = frame.shape[:2]
        m = 20
        ph = 150
        y1 = h - ph - m
        y2 = h - m
        glass_panel(frame, m, y1, w - m, y2, r=22, alpha=0.86)

        # left: live-letter ring
        ring_cx = m + 84
        ring_cy = (y1 + y2) // 2
        self._draw_letter_ring(frame, ring_cx, ring_cy, 46, label)

        # divider
        div_x = m + 168
        cv2.line(frame, (div_x, y1 + 24), (div_x, y2 - 24), C_PANEL_HI, 1, cv2.LINE_AA)

        # middle: current word
        wx = div_x + 26
        text(frame, "WORD", (wx, y1 + 36), 0.44, C_MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
        word_show = self.current_word if self.current_word else "…"
        wcol = C_TEXT if self.current_word else C_MUTED
        text(frame, word_show, (wx, y1 + 92), 1.3, wcol, 2)
        # underline cursor
        uw, _ = text_size(word_show, 1.3, 2)
        cv2.line(frame, (wx, y1 + 104), (wx + max(uw, 30), y1 + 104), C_VIOLET, 2, cv2.LINE_AA)

        # right: sentence (truncated to fit)
        sx = w // 2 + 40
        text(frame, "SENTENCE", (sx, y1 + 36), 0.44, C_MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
        sentence_str = " ".join(self.sentence)
        avail = (w - m - 20) - sx
        max_chars = max(4, avail // 16)
        if len(sentence_str) > max_chars:
            sentence_str = "…" + sentence_str[-(max_chars - 1):]
        text(frame, sentence_str if sentence_str else "…",
             (sx, y1 + 92), 0.85, C_AMBER if sentence_str else C_MUTED, 2)

    # ── footer hint row ───────────────────────────────────────────────────────
    def _draw_hint(self, frame):
        hints = "Hold a sign to type   •   space = end word   •   del = backspace   •   [C] clear   [Q] quit"
        tw, _ = text_size(hints, 0.42, 1, cv2.FONT_HERSHEY_SIMPLEX)
        x = (frame.shape[1] - tw) // 2
        text(frame, hints, (x, frame.shape[0] - 184), 0.42, C_MUTED, 1,
             cv2.FONT_HERSHEY_SIMPLEX)

    # ── main loop ──────────────────────────────────────────────────────────────
    def detect_from_webcam(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ASL] Error: Could not open webcam")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("[ASL] Webcam open. Press Q to quit, C to clear sentence.")

        win = 'ASL Translator'
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            now = time.time()
            dt = max(1e-3, now - self._last_t)
            self._last_t = now
            self.fps = lerp(self.fps, 1.0 / dt, 0.2)

            detections = self._run_inference(frame)
            detections.sort(key=lambda d: d[1], reverse=True)

            top_label, top_conf = '', 0.0
            if detections:
                top_label, top_conf, _ = detections[0]

            # temporal vote → stable active label
            active = self._vote(top_label)

            # draw boxes (primary = the voted/active one if present)
            for i, (label, conf, xyxy) in enumerate(detections):
                self._draw_detection_box(frame, label, conf, xyxy, primary=(i == 0))

            self._process_label(active)
            self._tick_anim(dt, active)

            self._draw_topbar(frame, top_conf)
            self._draw_hint(frame)
            self._draw_panel(frame, active, top_conf)

            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.current_word   = ""
                self.sentence       = []
                self.last_confirmed = ""
                print("[ASL] Cleared.")

        cap.release()
        cv2.destroyAllWindows()
        full = " ".join(self.sentence)
        if self.current_word:
            full += (" " if full else "") + self.current_word
        print(f"\n[ASL] Final translation: {full if full else '(nothing)'}")


if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    if not os.path.exists(model_path):
        print(f"[ASL] Model not found at '{model_path}', falling back to yolov8n.pt")
        model_path = 'yolov8n.pt'
    print("=" * 50)
    print("  ASL Hand-Sign → Word Translator")
    print("=" * 50)
    detector = ASLDetector(model_path=model_path)
    detector.detect_from_webcam()
