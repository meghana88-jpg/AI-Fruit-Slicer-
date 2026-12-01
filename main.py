
import cv2
import mediapipe as mp
import pygame
import random
import math
import sys

# =========================
# INITIALIZATION
# =========================
pygame.init()

WIDTH, HEIGHT = 1100, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI FRUIT SLICER")

clock = pygame.time.Clock()

FONT = pygame.font.SysFont("Arial", 28, bold=True)
BIG_FONT = pygame.font.SysFont("Arial", 65, bold=True)
SMALL_FONT = pygame.font.SysFont("Arial", 20)

# Colors
WHITE = (255, 255, 255)
BLACK = (15, 15, 25)
RED = (255, 70, 70)
GREEN = (80, 255, 120)
YELLOW = (255, 220, 50)
PURPLE = (180, 80, 255)
BLUE = (70, 180, 255)

# =========================
# WEBCAM
# =========================
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not detected!")
    pygame.quit()
    sys.exit()

# =========================
# MEDIAPIPE HAND TRACKING
# =========================
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)

# =========================
# GAME VARIABLES
# =========================
fruits = []
particles = []

score = 0
lives = 3

game_state = "menu"

finger_pos = None
previous_finger = None
trail = []

spawn_timer = 0
frame_timestamp = 0

fruit_colors = [
    (255, 70, 70),
    (255, 150, 30),
    (255, 220, 40),
    (70, 220, 100),
    (180, 70, 255),
    (60, 200, 255)
]

# =========================
# FRUIT CREATION
# =========================
def create_fruit():
    is_bomb = random.random() < 0.16

    fruit = {
        "x": random.randint(100, WIDTH - 100),
        "y": HEIGHT + 40,
        "vx": random.uniform(-3.5, 3.5),
        "vy": random.uniform(-15, -10),
        "radius": random.randint(28, 42),
        "color": BLACK if is_bomb else random.choice(fruit_colors),
        "bomb": is_bomb
    }

    fruits.append(fruit)


# =========================
# COLLISION DETECTION
# =========================
def point_segment_distance(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay

    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)

    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0, min(1, t))

    closest_x = ax + t * dx
    closest_y = ay + t * dy

    return math.hypot(px - closest_x, py - closest_y)


# =========================
# PARTICLE EFFECT
# =========================
def create_particles(x, y, color):
    for _ in range(15):
        particles.append({
            "x": x,
            "y": y,
            "vx": random.uniform(-5, 5),
            "vy": random.uniform(-6, 3),
            "life": random.randint(15, 30),
            "color": color
        })


# =========================
# DRAW TEXT
# =========================
def draw_text(text, font, color, x, y, center=False):
    surface = font.render(text, True, color)
    rect = surface.get_rect()

    if center:
        rect.center = (x, y)
    else:
        rect.topleft = (x, y)

    screen.blit(surface, rect)


# =========================
# RESET GAME
# =========================
def reset_game():
    global score, lives, fruits, particles
    global spawn_timer, previous_finger, trail, game_state

    score = 0
    lives = 3
    fruits = []
    particles = []
    trail = []
    spawn_timer = 0
    previous_finger = None

    game_state = "playing"


# =========================
# MAIN LOOP
# =========================
running = True

while running:

    clock.tick(60)

    # -------------------------
    # EVENTS
    # -------------------------
    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:
                running = False

            if event.key == pygame.K_SPACE and game_state == "menu":
                reset_game()

            if event.key == pygame.K_r and game_state == "gameover":
                reset_game()

    # =========================
    # CAMERA & HAND DETECTION
    # =========================
    success, frame = camera.read()

    finger_pos = None
    camera_surface = None

    if success:

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        frame_timestamp += 33

        result = detector.detect_for_video(
            mp_image,
            frame_timestamp
        )

        cam_h, cam_w, _ = frame.shape

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Index fingertip is landmark 8
            tip = hand[8]

            finger_x = int(tip.x * WIDTH)
            finger_y = int(tip.y * HEIGHT)

            finger_pos = (finger_x, finger_y)

        # Small camera preview
        preview = cv2.resize(frame, (280, 190))
        preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)

        camera_surface = pygame.image.frombuffer(
            preview_rgb.tobytes(),
            (280, 190),
            "RGB"
        )

    # =========================
    # BACKGROUND
    # =========================
    screen.fill((13, 15, 30))

    # Decorative stars
    for i in range(40):
        sx = (i * 97) % WIDTH
        sy = (i * 53) % HEIGHT

        pygame.draw.circle(
            screen,
            (35, 40, 65),
            (sx, sy),
            2
        )

    # =========================
    # MENU SCREEN
    # =========================
    if game_state == "menu":

        draw_text(
            "AI FRUIT SLICER",
            BIG_FONT,
            GREEN,
            WIDTH // 2,
            200,
            True
        )

        draw_text(
            "Slice fruits using your index finger!",
            FONT,
            WHITE,
            WIDTH // 2,
            300,
            True
        )

        draw_text(
            "Avoid bombs and don't miss fruits!",
            FONT,
            YELLOW,
            WIDTH // 2,
            355,
            True
        )

        draw_text(
            "Press SPACE to START",
            FONT,
            BLUE,
            WIDTH // 2,
            450,
            True
        )

        if camera_surface:
            screen.blit(camera_surface, (WIDTH - 300, HEIGHT - 210))

    # =========================
    # GAMEPLAY
    # =========================
    elif game_state == "playing":

        spawn_timer += 1

        # Spawn fruit
        if spawn_timer >= 35:
            create_fruit()
            spawn_timer = 0

        # Finger slicing
        if finger_pos:

            trail.append(finger_pos)

            if len(trail) > 12:
                trail.pop(0)

            if previous_finger:

                ax, ay = previous_finger
                bx, by = finger_pos

                # Slice line
                pygame.draw.line(
                    screen, PURPLE,
                    (ax, ay), (bx, by), 14
                )

                pygame.draw.line(
                    screen, WHITE,
                    (ax, ay), (bx, by), 5
                )

                # Check fruit collision
                for fruit in fruits[:]:

                    distance = point_segment_distance(
                        fruit["x"],
                        fruit["y"],
                        ax, ay,
                        bx, by
                    )

                    if distance < fruit["radius"] + 12:

                        fruits.remove(fruit)

                        if fruit["bomb"]:
                            lives -= 1
                            create_particles(
                                fruit["x"],
                                fruit["y"],
                                RED
                            )
                        else:
                            score += 10
                            create_particles(
                                fruit["x"],
                                fruit["y"],
                                fruit["color"]
                            )

            previous_finger = finger_pos

        else:
            previous_finger = None
            trail.clear()

        # Draw trail
        for i in range(len(trail) - 1):

            pygame.draw.line(
                screen,
                PURPLE,
                trail[i],
                trail[i + 1],
                4
            )

        # Move and draw fruits
        for fruit in fruits[:]:

            fruit["x"] += fruit["vx"]
            fruit["y"] += fruit["vy"]

            fruit["vy"] += 0.35

            # Fruit drawing
            if fruit["bomb"]:

                pygame.draw.circle(
                    screen,
                    BLACK,
                    (int(fruit["x"]), int(fruit["y"])),
                    fruit["radius"]
                )

                pygame.draw.circle(
                    screen,
                    RED,
                    (int(fruit["x"]), int(fruit["y"])),
                    fruit["radius"],
                    3
                )

                # Bomb fuse
                pygame.draw.line(
                    screen,
                    YELLOW,
                    (fruit["x"], fruit["y"] - fruit["radius"]),
                    (fruit["x"] + 12, fruit["y"] - fruit["radius"] - 12),
                    5
                )

            else:

                pygame.draw.circle(
                    screen,
                    fruit["color"],
                    (int(fruit["x"]), int(fruit["y"])),
                    fruit["radius"]
                )

                # Highlight
                pygame.draw.circle(
                    screen,
                    WHITE,
                    (int(fruit["x"] - 10), int(fruit["y"] - 10)),
                    6
                )

                # Leaf
                pygame.draw.ellipse(
                    screen,
                    GREEN,
                    (
                        fruit["x"] - 5,
                        fruit["y"] - fruit["radius"] - 10,
                        18,
                        10
                    )
                )

            # Missed fruit
            if fruit["y"] > HEIGHT + 60:

                fruits.remove(fruit)

                if not fruit["bomb"]:
                    lives -= 1

        # Particles
        for particle in particles[:]:

            particle["x"] += particle["vx"]
            particle["y"] += particle["vy"]
            particle["vy"] += 0.2
            particle["life"] -= 1

            pygame.draw.circle(
                screen,
                particle["color"],
                (int(particle["x"]), int(particle["y"])),
                4
            )

            if particle["life"] <= 0:
                particles.remove(particle)

        # UI
        draw_text(f"SCORE: {score}", FONT, YELLOW, 30, 25)
        draw_text(f"LIVES: {lives}", FONT, RED, 30, 70)

        draw_text(
            "Move your index finger to slice!",
            SMALL_FONT,
            WHITE,
            30,
            HEIGHT - 35
        )

        # Camera preview
        if camera_surface:
            screen.blit(camera_surface, (WIDTH - 300, 20))

        # Finger cursor
        if finger_pos:

            pygame.draw.circle(
                screen,
                PURPLE,
                finger_pos,
                22,
                4
            )

            pygame.draw.circle(
                screen,
                WHITE,
                finger_pos,
                10
            )

        # Game over
        if lives <= 0:
            game_state = "gameover"

    # =========================
    # GAME OVER
    # =========================
    if game_state == "gameover":

        draw_text(
            "GAME OVER",
            BIG_FONT,
            RED,
            WIDTH // 2,
            240,
            True
        )

        draw_text(
            f"FINAL SCORE: {score}",
            FONT,
            YELLOW,
            WIDTH // 2,
            340,
            True
        )

        draw_text(
            "Press R to RESTART",
            FONT,
            WHITE,
            WIDTH // 2,
            420,
            True
        )

        draw_text(
            "Press ESC to EXIT",
            SMALL_FONT,
            BLUE,
            WIDTH // 2,
            480,
            True
        )

    pygame.display.flip()

# =========================
# CLEANUP
# =========================
camera.release()
detector.close()
pygame.quit()
sys.exit()