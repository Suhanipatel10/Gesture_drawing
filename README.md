# Gesture-Based Drawing Application

A real-time, computer vision–driven drawing system that enables users to create, manipulate, and control digital artwork using only hand gestures — powered by OpenCV and MediaPipe.

---

##  Overview

This project transforms a standard webcam into an interactive drawing interface. By leveraging hand landmark detection, users can:

* Draw in mid-air with natural hand movements
* Create and manipulate geometric shapes
* Adjust colors and tools through gesture-based UI
* Switch seamlessly between free drawing and assisted modes

The system demonstrates practical applications of **gesture recognition**, **human-computer interaction**, and **real-time vision processing**.

---

## ✨ Key Features

### Freehand Drawing

* Draw using index finger tracking
* Smooth, continuous stroke rendering
* Dynamic interaction without physical input devices

### Shape Tools

* Add shapes (Rectangle, Circle, Triangle, Semicircle)
* Drag, reposition, and manipulate shapes in real time
* Rotate and scale using gesture-based controls

### Color Picker

* Interactive color selection using gesture hover
* Real-time preview and application
* Consistent color state management across tools

### Assist Mode vs Free Mode

* **Free Mode** → intuitive drawing
* **Assist Mode** → structured shape manipulation
* Clean separation of functionalities to avoid conflicts

### Smart Erasing

* Context-aware erase logic
* Shape deletion vs canvas clearing handled independently

### Real-Time Processing

* Low-latency gesture detection
* Smooth interaction pipeline
* Efficient frame-by-frame updates

### Gesture Controls

####  Freehand Mode

| Gesture                                | Action                 |
| -------------------------------------- | ---------------------- |
| Index finger                           | Freehand drawing       |
| Index + Middle + Ring                  | Open color picker      |
| Index + Middle + Thumb (inside picker) | Hover to preview color |
| Hold on same color (3–4 sec)           | Lock selected color    |
| Middle + Ring + Pinky                  | Enable Assist Mode     |

---

#### Assist Mode (Shape Interaction)

| Gesture                        | Action                                                |
| ------------------------------ | ----------------------------------------------------- |
| Pinky                          | Open shapes menu                                      |
| Finger count (1, 2, etc.)      | Select shape option (e.g., 1 = Rectangle, 2 = Circle) |
| Thumb only (in menu)           | Confirm selection & close menu                        |
| Index + Middle (on shape)      | Drag/move shape                                       |
| Pinch (thumb + index) on shape | Increase shape size                                   |
| Release pinch                  | Lock size                                             |
| Thumb + Index + Middle         | Rotate shape (90° clockwise per gesture)              |
| Thumb + Index (on shape)       | Erase selected shape                                  |
| Thumb + Pinky                  | Disable Assist Mode                                   |

---

#### Color & Canvas Controls

| Gesture                                   | Action                                  |
| ----------------------------------------- | --------------------------------------- |
| Color picker gestures (same as free mode) | Apply color to selected shape           |
| Open palm                                 | Clear canvas (freehand drawing only)    |
| —                                         | Shapes are NOT affected by canvas clear |
| Q (keyboard)                              | Quit application                        |

---

####  Important Notes

* Color picker works consistently for both free drawing and shapes
* Freehand drawings cannot be modified in Assist Mode
* Shapes must be erased individually in Assist Mode
* Canvas clearing does not remove shapes

---

## Tech Stack

* **Python**
* **OpenCV**
* **MediaPipe**
* **NumPy**

---

## How to Run (Development Mode)

```bash
pip install -r requirements.txt
python app.py
```

---

## Download & Run (Recommended)

1. Go to the **Releases** section
2. Download the `.exe` file
3. Run the application (no Python required)

---

## 🎥 Demo

*Watch the system in action below:*

https://github.com/user-attachments/assets/1bea154d-36e1-40c2-b27c-449263a35d1d

---

## Notes

* Requires a working webcam
* Optimized for Windows environment
* First launch may take a few seconds due to model loading

---

## Project Significance

This project demonstrates:

* Practical application of **computer vision in HCI**
* Real-time gesture-based interaction design
* Integration of ML models into user-facing systems
* UI/UX thinking applied to non-traditional interfaces

---

## Future Improvements

* Web-based version (MediaPipe JS / WebRTC)
* Multi-object selection
* Undo/Redo system
* Advanced brush controls (opacity, styles)

---

## Author

**Suhani Patel**

---

## ⭐ If you found this interesting

Consider giving the repository a star — it helps the project reach more people.
