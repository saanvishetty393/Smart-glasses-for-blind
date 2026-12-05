import cv2, numpy as np, pygame, time, os

pygame.mixer.init()
language = "kn"
last_played = {}
COOLDOWN = 5
KEYS = {
    ord('1'): "obstacle_ahead",
    ord('2'): "obstacle_close",
    ord('3'): "clear",
    ord('4'): "stairs",
    ord('5'): "door",
}

def play(alert):
    """Returns a status message for the screen."""
    path = f"audio/{alert}_{language}.mp3"
    if not os.path.exists(path):
        return "clip missing"
    now = time.time()
    if now - last_played.get(alert, 0) < COOLDOWN:
        return "cooldown"
    last_played[alert] = now
    pygame.mixer.Sound(path).play()
    return "playing"

label, status, shot = "No alert", "", 0
while True:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(frame, "SIMULATED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Alert: {label}  Lang: {language}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, status, (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("Sim", frame)
    k = cv2.waitKey(30) & 0xFF
    if k == ord('q'): break
    if k == ord('l'): language = "tulu" if language == "kn" else "kn"
    if k == ord('s'):
        shot += 1; cv2.imwrite(f"shot_{shot}.png", frame)
    if k in KEYS:
        label = KEYS[k]
        status = play(label)
cv2.destroyAllWindows()
