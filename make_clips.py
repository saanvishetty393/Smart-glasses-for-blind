from gtts import gTTS

# Placeholder Kannada phrases; B's real recordings will replace these files
phrases = {
    "person": "ವ್ಯಕ್ತಿ",
    "vehicle": "ವಾಹನ",
    "stairs": "ಮೆಟ್ಟಿಲು",
    "door": "ಬಾಗಿಲು",
    "obstacle": "ಮುಂದೆ ಅಡಚಣೆ",
    "obstacle_close": "ನಿಲ್ಲಿ, ತುಂಬಾ ಹತ್ತಿರ",
    "clear": "ದಾರಿ ಖಾಲಿ",
    "left": "ಎಡಕ್ಕೆ",
    "right": "ಬಲಕ್ಕೆ",
}
for name, text in phrases.items():
    gTTS(text=text, lang="kn").save(f"audio/{name}_kn.mp3")
    print("saved", name)
