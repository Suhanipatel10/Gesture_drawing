from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


WINDOW_NAME = "Live Hand Drawing"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
PICKER_X = 200
PICKER_Y = 170
PICKER_W = 300
PICKER_H = 260

SHAPE_PANEL_X = 20
SHAPE_PANEL_Y = 100
SHAPE_PANEL_W = 220
SHAPE_PANEL_H = 160
SHAPE_TILE_W = 188
SHAPE_TILE_H = 54
SHAPE_TILE_GAP = 10

SHAPE_OPTIONS = [
    ("RECT", "Rectangle"),
    ("CIRCLE", "Circle"),
    ("SQUARE", "Square"),
    ("TRIANGLE", "Triangle"),
    ("SEMICIRCLE", "Semicircle"),
]


def build_gradient_picker(width: int, height: int) -> np.ndarray:
    """Build a hue/value gradient used as the color picker surface."""

    hues = np.tile(np.linspace(0, 179, width, dtype=np.uint8), (height, 1))
    values = np.tile(np.linspace(255, 0, height, dtype=np.uint8)[:, None], (1, width))
    sats = np.full((height, width), 255, dtype=np.uint8)
    hsv = np.dstack((hues, sats, values))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


GRADIENT_PICKER = build_gradient_picker(PICKER_W, PICKER_H)


def finger_states(hand_landmarks, handedness_label: str) -> dict[str, bool]:

    # MediaPipe Tasks returns a plain list of 21 landmarks.
    landmarks = hand_landmarks

    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]

    if handedness_label == "Left":
        thumb_up = thumb_tip.x > thumb_ip.x
    else:
        thumb_up = thumb_tip.x < thumb_ip.x

    return {
        "thumb": thumb_up,
        "index": landmarks[8].y < landmarks[6].y,
        "middle": landmarks[12].y < landmarks[10].y,
        "ring": landmarks[16].y < landmarks[14].y,
        "pinky": landmarks[20].y < landmarks[18].y,
    }

def gesture_from_fingers(fingers: dict[str, bool]) -> str:
    """Map finger states to a simple gesture vocabulary."""

    thumb = fingers["thumb"]
    index = fingers["index"]
    middle = fingers["middle"]
    ring = fingers["ring"]
    pinky = fingers["pinky"]

    if index and middle and ring and pinky and thumb:
        return "CLEAR"
    if pinky and not thumb and not index and not middle and not ring:
        return "SHAPES_OPEN"
    if middle and ring and pinky and not thumb and not index:
        return "ASSIST_DRAW"
    if index and middle and not pinky and not thumb and not ring:
        return "SHAPE_DRAGGING"
    if index and middle and thumb and not pinky and not ring:
        return "SHAPE_ROTATE"
    if not index and not middle and not thumb and not pinky and not ring:
        return "LOCK"
    if thumb and not middle and not ring and not pinky and not index:
        return "FREE_DRAW"
    if thumb and pinky and not ring and not index and not middle:
        return "ASSIST_END"
    if index and not thumb and not middle and not ring and not pinky:
        return "DRAW"
    if index and middle and ring and not pinky and not thumb:
        return "PICKER_OPEN"
    if index and thumb and not middle and not ring and not pinky:
        return "ERASE"
    return "NONE"


def shape_menu_choice_from_fingers(fingers: dict[str, bool]) -> str | None:
    """Map finger-number gestures to menu choices."""

    thumb = fingers["thumb"]
    index = fingers["index"]
    middle = fingers["middle"]
    ring = fingers["ring"]
    pinky = fingers["pinky"]

    if index and not thumb and not middle and not ring and not pinky:
        return "RECT"
    if index and middle and not thumb and not ring and not pinky:
        return "CIRCLE"
    if index and middle and ring and not pinky and not thumb:
        return "SQUARE"
    if index and middle and ring and pinky and not thumb:
        return "TRIANGLE"
    if thumb and index and middle and ring and pinky:
        return "SEMICIRCLE"
    return None


def thumb_only(fingers: dict[str, bool]) -> bool:
    return fingers["thumb"] and not fingers["index"] and not fingers["middle"] and not fingers["ring"] and not fingers["pinky"]


def smooth_point(previous_point, current_point, alpha: float = 0.20):
    """Exponential moving average for cursor smoothing."""

    if previous_point is None:
        return current_point

    px, py = previous_point
    cx, cy = current_point
    return (
        int(px * (1.0 - alpha) + cx * alpha),
        int(py * (1.0 - alpha) + cy * alpha),
    )


def color_bucket(color: tuple[int, int, int], step: int = 24) -> tuple[int, int, int]:
    """Quantize a BGR color so tiny cursor jitter does not reset dwell timing."""

    return tuple(int(channel // step) for channel in color)


def pinch_distance(hand_landmarks) -> float:
    """Return the normalized distance between thumb tip and index tip."""

    landmarks = hand_landmarks
    wrist = landmarks[0]
    palm = landmarks[9]
    hand_scale = np.hypot(palm.x - wrist.x, palm.y - wrist.y)
    if hand_scale <= 1e-6:
        return 1.0
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    return np.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y) / hand_scale


def is_pinch_close(hand_landmarks, threshold: float = 0.35) -> bool:
    return pinch_distance(hand_landmarks) < threshold

def shape_tile_layout() -> list[tuple[str, str, tuple[int, int, int, int]]]:
    """Return the shape menu tiles and their screen rectangles."""

    tiles: list[tuple[str, str, tuple[int, int, int, int]]] = []
    start_x = SHAPE_PANEL_X + 12
    start_y = SHAPE_PANEL_Y + 42

    for idx, (shape_key, label) in enumerate(SHAPE_OPTIONS):
        col = idx % 2
        row = idx // 2
        x1 = start_x + col * (SHAPE_TILE_W + SHAPE_TILE_GAP)
        y1 = start_y + row * (SHAPE_TILE_H + SHAPE_TILE_GAP)
        x2 = x1 + SHAPE_TILE_W
        y2 = y1 + SHAPE_TILE_H
        tiles.append((shape_key, label, (x1, y1, x2, y2)))

    return tiles

def erase_shape_at_point(x: int, y: int, shapes: list[dict]) -> int | None:
    """Delete the top-most shape under the cursor and return its index."""

    hit_idx = get_shape_at_point(x, y, shapes)
    if hit_idx is None:
        return None
    shapes.pop(hit_idx)
    return hit_idx


def point_in_shape_panel(point) -> bool:
    """Return True when a point is inside the expanded shapes panel."""

    if point is None:
        return False

    px, py = point
    return (
        SHAPE_PANEL_X <= px <= SHAPE_PANEL_X + SHAPE_PANEL_W
        and SHAPE_PANEL_Y <= py <= SHAPE_PANEL_Y + SHAPE_PANEL_H
    )

def draw_label_box(frame, x1, y1, x2, y2, label, fill_color, active: bool = False):
    """Draw a labeled box used by the shape menu."""

    border_color = (255, 255, 255) if active else (70, 70, 70)
    cv2.rectangle(frame, (x1, y1), (x2, y2), fill_color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2)
    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
    tx = x1 + (x2 - x1 - text_size[0]) // 2
    ty = y1 + (y2 - y1 + text_size[1]) // 2
    cv2.putText(
        frame,
        label,
        (max(x1 + 6, tx), max(y1 + text_size[1] + 4, ty)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_shape(frame, shape, selected: bool = False):
    """Draw a shape object on the frame."""

    x = int(shape["x"])
    y = int(shape["y"])
    w = int(shape["w"])
    h = int(shape["h"])
    color = tuple(int(c) for c in shape["color"])
    filled = bool(shape.get("filled", True))
    thickness = -1 if filled else 2
    angle = shape.get("angle", 0)

    cx = x + w // 2
    cy = y + h // 2

    if shape["type"] == "RECT":
        rect = ((cx, cy), (w, h), angle)
        box = cv2.boxPoints(rect)
        box = np.int32(box)

        cv2.drawContours(frame, [box], 0, color, thickness)

        # selection border
        if selected:
            cv2.drawContours(frame, [box], 0, (255, 255, 255), 2)

    elif shape["type"] == "CIRCLE":
        radius = max(8, min(w, h) // 2)
        cv2.circle(frame, (cx, cy), radius, color, thickness, cv2.LINE_AA)

        if selected:
            cv2.circle(frame, (cx, cy), radius + 4, (255, 255, 255), 2, cv2.LINE_AA)

    elif shape["type"] == "TRIANGLE":

        pts = np.array([
            [cx, y],
            [x, y + h],
            [x + w, y + h]
        ], dtype=np.float32)

        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = cv2.transform(pts.reshape(-1, 1, 2), M)
        rotated = rotated.reshape(-1, 2).astype(np.int32)

        if filled:
            cv2.fillPoly(frame, [rotated], color)
        else:
            cv2.polylines(frame, [rotated], True, color, 2)

        if selected:
            cv2.polylines(frame, [rotated], True, (255, 255, 255), 2)

    elif shape["type"] == "SQUARE":
        side = min(w, h)
        cv2.rectangle(frame, (x, y), (x + side, y + side), color, thickness)

        if selected:
            cv2.rectangle(frame, (x, y), (x + side, y + side), (255, 255, 255), 2)

    elif shape["type"] == "SEMICIRCLE":

        radius = max(8, min(w, h) // 2)

        pts = []
        for ang in range(180, 360, 5):
            rad = np.radians(ang)
            px = cx + radius * np.cos(rad)
            py = cy + radius * np.sin(rad)
            pts.append([px, py])

        pts.append([cx - radius, cy]) 
        pts.append([cx + radius, cy]) 

        pts = np.array(pts, dtype=np.float32)

        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = cv2.transform(pts.reshape(-1, 1, 2), M)
        rotated = rotated.reshape(-1, 2).astype(np.int32)

        if filled:
            cv2.fillPoly(frame, [rotated], color)
        else:
            cv2.polylines(frame, [rotated], True, color, 2)

        if selected:
            cv2.polylines(frame, [rotated], True, (255, 255, 255), 2)

def get_shape_at_point(x: int, y: int, shapes: list[dict]) -> int | None:
    """Return the top-most shape index under a point."""

    for i in reversed(range(len(shapes))):
        s = shapes[i]
        sx = int(s["x"])
        sy = int(s["y"])
        sw = int(s["w"])
        sh = int(s["h"])
        if sx <= x <= sx + sw and sy <= y <= sy + sh:
            return i
    return None


def spawn_shape(shape_type: str, color: tuple[int, int, int], filled: bool = True) -> dict:

    base_x = FRAME_WIDTH // 2 - 60 + int(np.random.randint(-60, 61))
    base_y = FRAME_HEIGHT // 2 - 40 + int(np.random.randint(-40, 41))

    shape = {
        "type": shape_type,
        "x": base_x,
        "y": base_y,
        "w": 100,
        "h": 100,
        "color": tuple(color),
        "filled": filled,
        "angle": 0,
    }

    if shape_type == "RECT":
        shape["w"], shape["h"] = 120, 80

    if shape_type == "SQUARE":
        shape["w"], shape["h"] = 100, 100

    return shape



def draw_shape_icon(frame, shape_key: str, rect, color, active: bool = False):
    """Draw an outline-only preview icon for a single shape tile."""

    x1, y1, x2, y2 = rect
    border = (255, 255, 255) if active else (80, 80, 80)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 30, 30), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border, 2)

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    outline = (0, 0, 0)
    if shape_key == "circle":
        cv2.circle(frame, (cx, cy), 14, outline, 3, cv2.LINE_AA)
    elif shape_key == "triangle":
        pts = np.array([[cx, cy - 15], [cx - 16, cy + 12], [cx + 16, cy + 12]], dtype=np.int32)
        cv2.polylines(frame, [pts], True, outline, 3, cv2.LINE_AA)
    elif shape_key == "rectangle":
        cv2.rectangle(frame, (cx - 18, cy - 12), (cx + 18, cy + 12), outline, 3)
    elif shape_key == "square":
        cv2.rectangle(frame, (cx - 14, cy - 14), (cx + 14, cy + 14), outline, 3)


def draw_shapes_panel(frame, open_state: bool, selected_shape: str, cursor_point=None, hovered_shape=None, locked_shape=None):
    """Draw the shapes tool panel."""

    if not open_state:
        x1 = SHAPE_PANEL_X
        y1 = SHAPE_PANEL_Y
        x2 = x1 + 108
        y2 = y1 + 38
        cv2.rectangle(frame, (x1, y1), (x2, y2), (28, 28, 28), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(
            frame,
            "Shapes",
            (x1 + 12, y1 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return

    cv2.rectangle(
        frame,
        (SHAPE_PANEL_X, SHAPE_PANEL_Y),
        (SHAPE_PANEL_X + SHAPE_PANEL_W, SHAPE_PANEL_Y + SHAPE_PANEL_H),
        (18, 18, 18),
        -1,
    )
    cv2.rectangle(
        frame,
        (SHAPE_PANEL_X, SHAPE_PANEL_Y),
        (SHAPE_PANEL_X + SHAPE_PANEL_W, SHAPE_PANEL_Y + SHAPE_PANEL_H),
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "Shapes",
        (SHAPE_PANEL_X + 12, SHAPE_PANEL_Y + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Choose the number for which the shape you want to choose",
        (SHAPE_PANEL_X + 12, SHAPE_PANEL_Y + 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    for shape_key, label, rect in shape_tile_layout():
        active = shape_key == selected_shape
        hovered = shape_key == hovered_shape
        locked = shape_key == locked_shape
        draw_shape_icon(frame, shape_key, rect, (210, 210, 210), active=active or hovered or locked)
        x1, y1, x2, y2 = rect
        if locked:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
        elif hovered:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)
        elif active:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)
        cv2.putText(
            frame,
            label,
            (x1 + 8, y2 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )


def stamp_shape(canvas, shape_key: str, center, color, size: int = 72):
    """Paste an outline-only shape onto the RGBA drawing canvas."""

    if center is None:
        return

    cx, cy = center
    rgba = (0, 0, 0, 255)
    thickness = 4

    if shape_key == "circle":
        cv2.circle(canvas, (cx, cy), size // 2, rgba, thickness, cv2.LINE_AA)
    elif shape_key == "rectangle":
        cv2.rectangle(canvas, (cx - size // 2, cy - size // 3), (cx + size // 2, cy + size // 3), rgba, thickness)
    elif shape_key == "square":
        cv2.rectangle(canvas, (cx - size // 3, cy - size // 3), (cx + size // 3, cy + size // 3), rgba, thickness)
    elif shape_key == "triangle":
        pts = np.array(
            [
                [cx, cy - size // 2],
                [cx - size // 2, cy + size // 3],
                [cx + size // 2, cy + size // 3],
            ],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts], True, rgba, thickness, cv2.LINE_AA)


def draw_shape_outline(frame, shape_key: str, center, color=(0, 0, 0), size: int = 72, thickness: int = 4):
    """Draw a floating outline preview for a shape."""

    if center is None:
        return

    cx, cy = center
    if shape_key == "circle":
        cv2.circle(frame, (cx, cy), size // 2, color, thickness, cv2.LINE_AA)
    elif shape_key == "semicircle":
        radius = size // 2
        pts = []
        for angle in np.linspace(np.pi, 2.0 * np.pi, 64):
            pts.append((int(round(cx + radius * np.cos(angle))), int(round(cy + radius * np.sin(angle)))))
        arc = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [arc], False, color, thickness, cv2.LINE_AA)
    elif shape_key == "rectangle":
        cv2.rectangle(frame, (cx - size // 2, cy - size // 3), (cx + size // 2, cy + size // 3), color, thickness)
    elif shape_key == "square":
        cv2.rectangle(frame, (cx - size // 3, cy - size // 3), (cx + size // 3, cy + size // 3), color, thickness)
    elif shape_key == "triangle":
        pts = np.array(
            [
                [cx, cy - size // 2],
                [cx - size // 2, cy + size // 3],
                [cx + size // 2, cy + size // 3],
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [pts], True, color, thickness, cv2.LINE_AA)

def draw_ui(frame, selected_color_name, current_tool, status_text):
    height, width = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 150), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

    cv2.putText(
        frame,
        "Live Hand Drawing",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


    cv2.putText(
        frame,
        f"Tool: {current_tool} | Color: {selected_color_name}",
        (width - 420, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        status_text,
        (width - 420, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, height - 88), (width, height), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)
    cv2.putText(
        frame,
        "Tip: use a bright background and keep your hand inside the camera view for best tracking.",
        (20, height - 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Picker",
        (20, height - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def sample_picker_color(cursor_x: int, cursor_y: int) -> tuple[int, int, int]:
    """Sample a BGR color from the gradient picker surface."""

    local_x = int(np.clip(cursor_x - PICKER_X, 0, PICKER_W - 1))
    local_y = int(np.clip(cursor_y - PICKER_Y, 0, PICKER_H - 1))
    bgr = GRADIENT_PICKER[local_y, local_x]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_color_picker(frame, cursor_point, preview_color, dwell_progress: float, active: bool):
    """Render the modal gradient color picker."""

    overlay = frame.copy()
    cv2.rectangle(overlay, (PICKER_X - 14, PICKER_Y - 44), (PICKER_X + PICKER_W + 14, PICKER_Y + PICKER_H + 24), (18, 18, 18), -1)
    frame[:] = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    cv2.rectangle(frame, (PICKER_X - 14, PICKER_Y - 44), (PICKER_X + PICKER_W + 14, PICKER_Y + PICKER_H + 24), (255, 255, 255), 2)
    frame[PICKER_Y:PICKER_Y + PICKER_H, PICKER_X:PICKER_X + PICKER_W] = GRADIENT_PICKER

    cv2.putText(
        frame,
        "Color Picker",
        (PICKER_X, PICKER_Y - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Move index + middle + thumb finger over the gradient",
        (PICKER_X, PICKER_Y + PICKER_H + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Hold shade to lock",
        (PICKER_X + 138, PICKER_Y - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    if cursor_point is not None:
        cx, cy = cursor_point
        cx = int(np.clip(cx, PICKER_X, PICKER_X + PICKER_W - 1))
        cy = int(np.clip(cy, PICKER_Y, PICKER_Y + PICKER_H - 1))
        cv2.circle(frame, (cx, cy), 8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 3, preview_color, -1, cv2.LINE_AA)

    bar_x1 = PICKER_X
    bar_y1 = PICKER_Y + PICKER_H + 4
    bar_x2 = PICKER_X + PICKER_W
    bar_y2 = bar_y1 + 10
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (40, 40, 40), -1)
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (255, 255, 255), 1)
    fill_x2 = int(bar_x1 + (bar_x2 - bar_x1) * np.clip(dwell_progress, 0.0, 1.0))
    cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x2, bar_y2), preview_color, -1)

    preview_x1 = PICKER_X + PICKER_W + 20
    preview_y1 = PICKER_Y + 20
    preview_x2 = preview_x1 + 70
    preview_y2 = preview_y1 + 70
    cv2.rectangle(frame, (preview_x1, preview_y1), (preview_x2, preview_y2), preview_color, -1)
    cv2.rectangle(frame, (preview_x1, preview_y1), (preview_x2, preview_y2), (255, 255, 255), 2)
    cv2.putText(
        frame,
        "Picked",
        (preview_x1, preview_y1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    if active:
        cv2.putText(
            frame,
            "LOCKED",
            (preview_x1, preview_y2 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )


def draw_rgba_line(canvas, p1, p2, rgba, thickness):
    cv2.line(canvas, p1, p2, rgba, thickness, cv2.LINE_AA)


def blend_canvas(frame_bgr, canvas_rgba):
    alpha = canvas_rgba[:, :, 3:4].astype(np.float32) / 255.0
    stroke_rgb = canvas_rgba[:, :, :3].astype(np.float32)
    frame_rgb = frame_bgr.astype(np.float32)
    out = frame_rgb * (1.0 - alpha) + stroke_rgb * alpha
    return out.astype(np.uint8)


def ensure_model_file() -> Path:
    """Download the hand landmarker model if it is missing."""

    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        return MODEL_PATH

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Could not download hand_landmarker.task automatically. "
            "Check your internet connection or download it manually from "
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task"
        ) from exc

    return MODEL_PATH


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam. Make sure camera access is allowed.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    selected_color_name = "Custom"
    selected_color = (0, 0, 255)
    current_tool = "Pen"
    status_text = "Show a hand to begin"

    prev_point = None
    canvas = None
    picker_open = False
    picker_preview_color = selected_color
    picker_cursor = None
    picker_hover_bucket = None
    picker_hover_start_ms = 0
    picker_dwell_ms = 2000
    picker_rearm_frames = 0
    draw_mode = "free"
    assist_stroke_points: list[tuple[int, int]] = []
    assist_stroke_active = False
    fill_mode = True
    shapes: list[dict] = []
    selected_shape_idx = None
    shape_menu_open = False
    shape_menu_rearm_frames = 0
    shape_menu_hover_key = None
    shape_menu_hover_fired = False
    shape_menu_pending_idx = None
    # shape_pinch_down = False
    # shape_active_action = None
    shape_active_idx = None
    shape_drag_prev = None
    # rotation_triggered = False
    prev_gesture = "NONE"

    model_path = ensure_model_file()
    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.65,
    )

    with vision.HandLandmarker.create_from_options(options) as hands:
        last_timestamp_ms = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                status_text = "Camera frame not available"
                continue

            frame = cv2.flip(frame, 1)
            if canvas is None or canvas.shape[:2] != frame.shape[:2]:
                canvas = np.zeros((frame.shape[0], frame.shape[1], 4), dtype=np.uint8)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = max(last_timestamp_ms + 1, time.monotonic_ns() // 1_000_000)
            last_timestamp_ms = timestamp_ms
            results = hands.detect_for_video(mp_image, timestamp_ms)

            gesture = "NONE"
            dwell_progress = 0.0

            if results.hand_landmarks:
                hand_landmarks = results.hand_landmarks[0]
                handedness_label = "Right"
                if results.handedness:
                    handedness_label = results.handedness[0][0].category_name
                    handedness_label = "Left" if handedness_label == "Right" else "Right"

                vision.drawing_utils.draw_landmarks(
                    frame,
                    hand_landmarks,
                    vision.HandLandmarksConnections.HAND_CONNECTIONS,
                )

                fingers = finger_states(hand_landmarks, handedness_label)
                gesture = gesture_from_fingers(fingers)
                pinch_close = is_pinch_close(hand_landmarks)
                advanced_tools_active = draw_mode == "assist"
                if shape_menu_rearm_frames > 0:
                    shape_menu_rearm_frames -= 1

                if gesture == "ASSIST_DRAW":
                    draw_mode = "assist"
                    advanced_tools_active = True
                    current_tool = "Assist Tools"
                    status_text = "Assist mode on: shapes and shape color are unlocked"
                    prev_point = None
                elif gesture == "ASSIST_END":
                    draw_mode = "free"
                    advanced_tools_active = False
                    shape_menu_open = False
                    shape_menu_hover_key = None
                    shape_menu_hover_fired = False
                    shape_menu_pending_idx = None
                    # shape_active_action = None
                    shape_active_idx = None
                    shape_drag_prev = None
                    # shape_pinch_down = False
                    current_tool = "Pen"
                    status_text = "Assist mode off: free drawing enabled"
                    prev_point = None

                h, w = frame.shape[:2]
                index_tip = hand_landmarks[8]
                ix = int(index_tip.x * w)
                iy = int(index_tip.y * h)

                if not advanced_tools_active and gesture == "SHAPES_OPEN":
                    status_text = "Turn on assist mode to use shapes"
                    gesture = "NONE"
                    prev_point = None
                elif advanced_tools_active and not shape_menu_open and gesture == "SHAPES_OPEN" and prev_gesture != "SHAPES_OPEN" and shape_menu_rearm_frames <= 0:
                    shape_menu_open = True
                    shape_menu_hover_key = None
                    shape_menu_hover_fired = False
                    shape_menu_pending_idx = None
                    # shape_active_action = None
                    shape_active_idx = None
                    shape_drag_prev = None
                    current_tool = "Shapes"
                    status_text = "Shape menu opened"
                    prev_point = None
                elif shape_menu_open:
                    shape_choice = shape_menu_choice_from_fingers(fingers)
                    if shape_choice is not None:
                        shape_menu_hover_key = shape_choice
                        current_tool = "Shapes"
                        if shape_menu_pending_idx is None:
                            new_shape = spawn_shape(shape_choice, selected_color, fill_mode)
                            shapes.append(new_shape)
                            shape_menu_pending_idx = len(shapes) - 1
                            selected_shape_idx = shape_menu_pending_idx
                            shape_menu_hover_fired = True
                        else:
                            pending_shape = shapes[shape_menu_pending_idx]
                            if pending_shape["type"] != shape_choice:
                                if 0 <= shape_menu_pending_idx < len(shapes):
                                    shapes.pop(shape_menu_pending_idx)
                                    if selected_shape_idx is not None:
                                        if selected_shape_idx == shape_menu_pending_idx:
                                            selected_shape_idx = None
                                        elif selected_shape_idx > shape_menu_pending_idx:
                                            selected_shape_idx -= 1
                                new_shape = spawn_shape(shape_choice, selected_color, fill_mode)
                                shapes.append(new_shape)
                                shape_menu_pending_idx = len(shapes) - 1
                                selected_shape_idx = shape_menu_pending_idx
                        shape_menu_hover_fired = True
                        status_text = f"{shape_choice} ready. Open thumb to close."
                    elif thumb_only(fingers):
                        shape_menu_open = False
                        shape_menu_hover_key = None
                        shape_menu_hover_fired = False
                        shape_menu_pending_idx = None
                        shape_menu_rearm_frames = 12
                        prev_gesture = "NONE"
                        status_text = "Shape selection complete"
                    else:
                        status_text = "Show 1 finger for rectangle or 2 fingers for circle and so on, then thumb to close"
                    gesture = "NONE"
                    prev_point = None

                if advanced_tools_active and selected_shape_idx is not None and 0 <= selected_shape_idx < len(shapes):
                    shapes[selected_shape_idx]["filled"] = fill_mode

                shape_handling_active = False
                if advanced_tools_active and not shape_menu_open:

                    if thumb_only(fingers):
                        selected_shape_idx = None
                        shape_active_idx = None
                        shape_drag_prev = None

                    if shape_active_idx is None:   # only when NOT dragging

                        hit_idx = get_shape_at_point(ix, iy, shapes)

                        if hit_idx is not None:
                            selected_shape_idx = hit_idx

                    if gesture == "SHAPE_ROTATE":

                        if selected_shape_idx is not None and 0 <= selected_shape_idx < len(shapes):
                            active_shape = shapes[selected_shape_idx]
                            if prev_gesture != "SHAPE_ROTATE":
                                current_angle = active_shape.get("angle", 0)
                                active_shape["angle"] = (current_angle + 90) % 360

                                shape_handling_active = True
                                current_tool = "Shapes"
                                status_text = f"Rotated {active_shape['type'].lower()}"


                    elif gesture == "SHAPE_DRAGGING":

                        hit_idx = get_shape_at_point(ix, iy, shapes)

                        if hit_idx is not None and shape_active_idx is None:
                            shape_active_idx = hit_idx
                            selected_shape_idx = hit_idx
                            shape_drag_prev = (ix, iy)

                            shape = shapes.pop(hit_idx)
                            shapes.append(shape)
                            selected_shape_idx = len(shapes) - 1
                            shape_active_idx = selected_shape_idx

                        if shape_active_idx is not None and 0 <= shape_active_idx < len(shapes):
                            active_shape = shapes[shape_active_idx]

                            if shape_drag_prev is None:
                                shape_drag_prev = (ix, iy)

                            dx = ix - shape_drag_prev[0]
                            dy = iy - shape_drag_prev[1]

                            active_shape["x"] += dx
                            active_shape["y"] += dy

                            shape_drag_prev = (ix, iy)

                            shape_handling_active = True
                            current_tool = "Shapes"
                            status_text = f"Dragging {active_shape['type'].lower()}"

                    elif pinch_close and fingers["index"] and not fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:

                        # hit_idx = get_shape_at_point(ix, iy, shapes)

                        if selected_shape_idx is not None and 0 <= selected_shape_idx < len(shapes):
                            active_shape = shapes[selected_shape_idx]

                            growth = 1.01 

                            active_shape["w"] = int(active_shape["w"] * growth)
                            active_shape["h"] = int(active_shape["h"] * growth)

                            if active_shape["type"] == "CIRCLE":
                                side = max(active_shape["w"], active_shape["h"])
                                active_shape["w"] = side
                                active_shape["h"] = side

                            shape_handling_active = True
                            current_tool = "Shapes"
                            status_text = f"Scaling {active_shape['type'].lower()}"


                if gesture == "NONE":
                    shape_active_idx = None
                    # shape_active_action = None
                    shape_drag_prev = None
                    # rotation_triggered = False
                if not shape_menu_open and pinch_close:
                    hit_idx = get_shape_at_point(ix, iy, shapes)
                    if hit_idx is not None:
                        shape_drag_prev = None
                    

                if picker_open:
                    if gesture == "SHAPE_ROTATE":
                        picker_cursor = smooth_point(picker_cursor, (ix, iy))
                        picker_preview_color = sample_picker_color(*picker_cursor)
                        if advanced_tools_active and selected_shape_idx is not None and 0 <= selected_shape_idx < len(shapes):
                            shapes[selected_shape_idx]["color"] = picker_preview_color
                        current_bucket = color_bucket(picker_preview_color)
                        if current_bucket != picker_hover_bucket:
                            picker_hover_bucket = current_bucket
                            picker_hover_start_ms = timestamp_ms

                        dwell_elapsed = timestamp_ms - picker_hover_start_ms
                        dwell_progress = min(1.0, dwell_elapsed / float(picker_dwell_ms))
                        if dwell_elapsed >= picker_dwell_ms:
                            selected_color = picker_preview_color
                            selected_color_name = "Custom"
                            current_tool = "Pen"
                            picker_open = False
                            picker_cursor = None
                            picker_hover_bucket = None
                            picker_hover_start_ms = 0
                            picker_rearm_frames = 12
                            if advanced_tools_active and selected_shape_idx is not None and 0 <= selected_shape_idx < len(shapes):
                                shapes[selected_shape_idx]["color"] = selected_color
                            status_text = f"Color selected: RGB{selected_color}"
                        else:
                            remaining = max(0.0, (picker_dwell_ms - dwell_elapsed) / 1000.0)
                            status_text = f"Hold steady to lock color ({remaining:.1f}s)"
                        prev_point = None
                    else:
                        status_text = "Picker open: use index + niddle + ring fingers to navigate"
                        prev_point = None
                elif gesture in ("ASSIST_DRAW", "FREE_DRAW"):
                    prev_point = None
                elif gesture == "CLEAR":
                    canvas[:] = 0
                    prev_point = None
                    picker_open = False
                    picker_cursor = None
                    picker_rearm_frames = 12
                    status_text = "Canvas cleared"
                elif gesture == "PICKER_OPEN" and picker_rearm_frames == 0:
                    picker_open = True
                    picker_cursor = (ix, iy)
                    picker_preview_color = sample_picker_color(ix, iy)
                    picker_hover_bucket = color_bucket(picker_preview_color)
                    picker_hover_start_ms = timestamp_ms
                    current_tool = "Picker"
                    status_text = "Picker opened"
                    prev_point = None
                elif gesture == "ERASE":
                    if not advanced_tools_active:
                        current_tool = "Eraser"
                        status_text = "Erasing"
                        if prev_point is not None:
                            draw_rgba_line(canvas, prev_point, (ix, iy), (0, 0, 0, 0), 28)
                        prev_point = (ix, iy)
                    elif not shape_handling_active:
                        erased_shape_idx = erase_shape_at_point(ix, iy, shapes)
                        if erased_shape_idx is not None:
                            if selected_shape_idx is not None:
                                if selected_shape_idx == erased_shape_idx:
                                    selected_shape_idx = None
                                elif selected_shape_idx > erased_shape_idx:
                                    selected_shape_idx -= 1
                            shape_active_idx = None
                            # shape_active_action = None
                            shape_drag_prev = None
                            current_tool = "Shapes"
                            status_text = "Shape erased"
                            prev_point = None
                        else:
                            current_tool = "Shapes"
                            status_text = "Assist mode: only shapes can be erased"
                            prev_point = None
                elif gesture == "DRAW":
                    if advanced_tools_active:
                        current_tool = "Assist Tools"
                        status_text = "Assist mode active: free drawing is paused"
                        prev_point = None
                    else:
                        current_tool = "Pen"
                        status_text = f"Drawing with {selected_color_name}"
                        if prev_point is not None:
                            b, g, r = selected_color
                            draw_rgba_line(canvas, prev_point, (ix, iy), (b, g, r, 255), 6)
                        prev_point = (ix, iy)
                else:
                    prev_point = None
                    if picker_open:
                        status_text = "Move index + middle + ring fingers in the picker"
                    elif advanced_tools_active:
                        status_text = "Assist mode active: open shapes menu with pinky"
                    else:
                        status_text = "Free draw mode active"
                    if not advanced_tools_active and not picker_open:
                        status_text = "Show three fingers to open color picker"
            else:
                prev_point = None
                status_text = "No hand detected"

            if not picker_open and picker_rearm_frames > 0:
                picker_rearm_frames -= 1

            # Blend the drawing canvas over the live camera.
            for i, shape in enumerate(shapes):
                draw_shape(frame, shape, selected=(i == selected_shape_idx))
            frame = blend_canvas(frame, canvas)
            if assist_stroke_active and len(assist_stroke_points) > 1:
                preview_pts = np.array(assist_stroke_points, dtype=np.int32).reshape(-1, 1, 2)
                b, g, r = selected_color
                cv2.polylines(frame, [preview_pts], False, (b, g, r), 3, cv2.LINE_AA)
            draw_ui(frame, selected_color_name, current_tool, status_text)
            draw_shapes_panel(
                frame,
                shape_menu_open,
                shape_menu_hover_key if shape_menu_open else "",
                hovered_shape=shape_menu_hover_key if shape_menu_open else None,
                locked_shape=shape_menu_hover_key if (shape_menu_open and shape_menu_hover_fired) else None,
            )
            if picker_open:
                draw_color_picker(frame, picker_cursor, picker_preview_color, dwell_progress, False)

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                canvas[:] = 0
                prev_point = None
                status_text = "Canvas cleared"
            if key == ord("f"):
                fill_mode = not fill_mode
                if selected_shape_idx is not None and 0 <= selected_shape_idx < len(shapes):
                    shapes[selected_shape_idx]["filled"] = fill_mode
                status_text = "Fill mode on" if fill_mode else "Fill mode off"
            prev_gesture = gesture

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
