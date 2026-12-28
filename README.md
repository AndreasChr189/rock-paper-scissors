# Rock Paper Scissors – Hand Tracking

A Python Rock Paper Scissors game that uses your webcam and **MediaPipe hand tracking** to recognize hand gestures in real time.

Play against the computer using physical hand gestures, keep track of your score, and discover a secret move!

## Features

- **Real-time hand tracking** using MediaPipe.
- **Gesture recognition** for Rock, Paper and Scissors.
- **Computer opponent** with randomly selected moves.
- **Live scoreboard** tracking both players' scores.
- **Countdown system** before each round.
- **Visual animations**, including a shaking hand during the countdown and gestures for rock paper and scissors.

## Requirements

- Python 3.9+
- A working webcam.
- The `hand_landmarker.task` MediaPipe model file.

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/AndreasChr189/rock-paper-scissors.git
   ```

2. Navigate into the project directory:

   ```bash
   cd rock-paper-scissors
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Make sure `hand_landmarker.task` is in the same directory as the Python script.

## Usage

Run the game:

```bash
python main.py
```

Make sure your webcam is connected and allow camera access if prompted.

## Controls

| Key | Action |
|---|---|
| `SPACE` | Start a new round |
| `Q` | Quit the game |

## Gestures

| Gesture | Hand position |
|---|---|
| Rock | All four fingers closed |
| Paper | All four fingers extended |
| Scissors | Index and middle fingers extended |

## Technologies Used

- **Python** – Main programming language.
- **OpenCV** – Webcam access, image processing and visual rendering.
- **MediaPipe** – Hand landmark detection.
- **NumPy** – Image arrays and drawing surfaces.

## Project Structure

```text
Rock-Paper-Scissors/
│
├── main.py
├── requirements.txt
├── hand_landmarker.task
└── README.md
```

## License

This project is open-source and available for personal and educational use.
