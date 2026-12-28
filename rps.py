import math, os, random, time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

FOLDER = os.path.dirname(os.path.abspath(__file__))
BEATS = { "Rock": "Scissors", "Paper": "Rock", "Scissors": "Paper"}

def read_move(points):
    up = [math.dist(points[tip], points[0]) > math.dist(points[tip - 2], points[0])
          for tip in (8, 12, 16, 20)]
    if up == [False, False, False, False]:
        return "Rock"
    if up == [True, True, True, True]:
        return "Paper"
    if up == [True, True, False, False]:
        return "Scissors"
    if up == [False, True, False, False]:
        return "Secret"
    return None

def draw_hand(move, shake=0):
    screen = np.zeros((450, 400, 3), dtype=np.uint8)   

    thumb = ([(155, 370), (120, 335), (95, 300), (75, 270)],
             [(155, 370), (135, 325), (160, 300), (195, 295)])
    index = ([(150, 270), (138, 205), (130, 160), (124, 115)],
             [(150, 270), (145, 230), (150, 265), (155, 295)])
    middle = ([(190, 260), (188, 185), (187, 135), (186, 85)],
              [(190, 260), (190, 218), (191, 255), (192, 290)])
    ring = ([(230, 270), (238, 200), (243, 155), (248, 110)],
            [(230, 270), (233, 228), (232, 262), (230, 295)])
    little = ([(265, 290), (283, 240), (295, 205), (307, 170)],
              [(265, 290), (270, 255), (267, 282), (262, 305)])

    is_open = {
        "Rock":     [False, False, False, False, False],
        "Paper":    [True, True, True, True, True],
        "Scissors": [False, True, True, False, False],
    }[move]

    points = [(200, 400)]   
    for finger, opened in zip([thumb, index, middle, ring, little], is_open):
        points += finger[0] if opened else finger[1]
    points = [(x, y + shake) for x, y in points]

    lines = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
             (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
             (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
    for a, b in lines:
        cv2.line(screen, points[a], points[b], (150, 190, 240), 18)

    cv2.putText(screen, move, (20, 40), cv2.FONT_HERSHEY_PLAIN, 2,
                (255, 255, 255), 2)
    return screen

def draw_angry_face():
    screen = np.zeros((450, 400, 3), dtype=np.uint8)
    black = (0, 0, 0)

    cv2.circle(screen, (200, 225), 150, (0, 0, 230), -1)
    cv2.line(screen, (110, 140), (175, 180), black, 14)
    cv2.line(screen, (290, 140), (225, 180), black, 14)
    cv2.circle(screen, (145, 200), 16, black, -1)
    cv2.circle(screen, (255, 200), 16, black, -1)
    cv2.ellipse(screen, (200, 320), (70, 45), 0, 180, 360, black, 10)

    return screen

def draw_hud(you, computer, message):
    hud = np.zeros((360, 600, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def write(text, x, y, size=0.7, color=(255, 255, 255), thickness=1):
        cv2.putText(hud, text, (x, y), font, size, color, thickness, cv2.LINE_AA)

    write("ROCK PAPER SCISSORS", 120, 40, 1, (255, 0, 255), 2)

    write("YOU", 110, 90)
    write("COMPUTER", 390, 90)
    write(str(you), 120, 160, 2, (0, 255, 0), 3)
    write(str(computer), 430, 160, 2, (0, 0, 255), 3)

    cv2.line(hud, (30, 185), (570, 185), (90, 90, 90), 1)
    write(message, 30, 225, 0.7, (0, 255, 255), 2)
    cv2.line(hud, (30, 250), (570, 250), (90, 90, 90), 1)

    write("CONTROLS", 30, 285, 0.7, (255, 0, 255), 2)
    write("SPACE = play a round", 30, 315)
    write("Q = quit", 30, 345)
    return hud

with open(os.path.join(FOLDER, "hand_landmarker.task"), "rb") as f:
    model = f.read()

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_buffer=model),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1)

cap = cv2.VideoCapture(0)
you, computer = 0, 0
countdown_start = None
message = "Press SPACE to play"
computer_move = None
timestamp = -1

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.flip(img, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        timestamp = max(timestamp + 1, int(time.perf_counter() * 1000))
        result = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)

        move = None
        if result.hand_landmarks:
            h, w = img.shape[:2]
            points = [(int(p.x * w), int(p.y * h)) for p in result.hand_landmarks[0]]
            move = read_move(points)

        if countdown_start is not None:
            left = 3 - (time.time() - countdown_start)
            if left > 0:
                message = f"Get ready... {int(left) + 1}"
            else:
                countdown_start = None
                if move is None:
                    message = "Couldn't read your hand. Press SPACE"
                elif move == "Secret":
                    message = "Not nice! My point. Press SPACE"
                    computer += 1
                else:
                    choice = random.choice(list(BEATS))
                    if choice == move:
                        outcome = "Draw"
                    elif BEATS[move] == choice:
                        outcome = "You win!"
                        you += 1
                    else:
                        outcome = "Computer wins"
                        computer += 1
                    message = f"{move} vs {choice}: {outcome}"

        cv2.imshow("Scoreboard", draw_hud(you, computer, message))
        cv2.imshow("Rock Paper Scissors", img)

        if countdown_start is not None:
            shake = int(20 * math.sin(time.time() * 12))
            virtual = draw_hand("Rock", shake)
        elif message.startswith("Not nice"):
            virtual = draw_angry_face()
        else:
            if message.startswith("Couldn't"):
                computer_move = None
            elif " vs " in message:
                computer_move = message.split(" vs ")[1].split(":")[0]

            if computer_move:
                virtual = draw_hand(computer_move)
            else:
                virtual = np.zeros((450, 400, 3), dtype=np.uint8)
        cv2.imshow("Computer", virtual)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 32 and countdown_start is None:   
            countdown_start = time.time()

cap.release()
cv2.destroyAllWindows()