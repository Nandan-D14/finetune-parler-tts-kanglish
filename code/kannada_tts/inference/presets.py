"""Speaker presets, emotion templates, and showcase scripts for Kannada Parler-TTS."""

LOCKED_MODE_CLAUSES = {
    "energetic_storyteller": "with lively, expressive intonation at a brisk conversational pace",
    "expressive_conversational": "with warm, natural everyday intonation at a moderate conversational pace",
    "casual_calm": "with gentle, reassuring warmth at a smooth moderate pace",
    "crisp_professional": "with clear, confident articulation at a steady moderate pace",
    "conversational": "with warm, natural everyday intonation at a moderate conversational pace",
    "narration": "with gentle, reassuring warmth at a smooth moderate pace",
    "command": "with clear, confident articulation at a steady moderate pace",
    "news": "with clear, confident articulation at a steady moderate pace",
}

EMOTION_TEMPLATES = {
    "happy": (
        "{spk} speaks in a bright, cheerful, and joyful happy tone full of warmth, excitement, "
        "and lively animated pitch at an upbeat pace. Very clear close-sounding studio audio with no background noise."
    ),
    "sad": (
        "{spk} speaks slowly in a soft, low-pitched, deeply sorrowful and heartbroken sad tone, "
        "heavy with grief and quiet emotion. Very clear close-sounding studio audio with no background noise."
    ),
    "anger": (
        "{spk} speaks in a sharp, firm, intense, and frustrated angry tone with strong emphasis "
        "and forceful delivery. Very clear close-sounding studio audio with no background noise."
    ),
    "surprise": (
        "{spk} speaks in a highly animated, higher-pitched, astonished, and amazed surprised tone "
        "with wide pitch swings. Very clear close-sounding studio audio with no background noise."
    ),
    "fear": (
        "{spk} speaks in a tense, anxious, urgent, and fearful tone with worried emotional depth "
        "at a slightly hurried pace. Very clear close-sounding studio audio with no background noise."
    ),
    "disgust": (
        "{spk} speaks in an emphatic, displeased, and strongly dissatisfied tone with clear expressive inflection. "
        "Very clear close-sounding studio audio with no background noise."
    ),
}

EMOTION_SHOWCASE_SAMPLES = [
    (
        "01_Happy_Joyful",
        "happy",
        "ವಾವ್ ಸೂಪರ್! ಕೊನೆಗೂ ನಮ್ಮ ಇಡೀ ಟೀಮ್ ಕಷ್ಟಪಟ್ಟು ಮಾಡಿದ ಪ್ರಾಜೆಕ್ಟ್ ಗ್ರ್ಯಾಂಡ್ ಸಕ್ಸಸ್ ಆಯ್ತು, ನಂಗೆ ಇವತ್ತು ಎಷ್ಟು ಖುಷಿ ಆಗ್ತಿದೆ ಗೊತ್ತಾ!",
    ),
    (
        "02_Sad_Heartbroken",
        "sad",
        "ಅಯ್ಯೋ... ಎಷ್ಟು ದಿನದಿಂದ ಕಾದಿದ್ದೆ ಗೊತ್ತಾ, ಆದ್ರೆ ಕೊನೆ ಕ್ಷಣದಲ್ಲಿ ಎಲ್ಲಾನೂ ಕೈ ತಪ್ಪಿ ಹೋಯ್ತು ಅನ್ನೋವಾಗ ಮನಸ್ಸಿಗೆ ತುಂಬಾ ನೋವಾಗುತ್ತೆ.",
    ),
    (
        "03_Angry_Frustrated",
        "anger",
        "ಎಷ್ಟು ಸಲ ಹೇಳ್ಬೇಕು ನಿಮಗೆ ಇದೇ ಮಾತನ್ನ! ಬೆಳಿಗ್ಗೆಯಿಂದ ಮೂರು ಸಲ ಕಾಲ್ ಮಾಡಿದ್ರೂ ಯಾರೂ ಸರಿಯಾಗಿ ರೆಸ್ಪಾನ್ಸ್ ಮಾಡ್ತಿಲ್ಲ ಅಂದ್ರೆ ಏನರ್ಥ ಇದು!",
    ),
    (
        "04_Surprised_Amazed",
        "surprise",
        "ಏನು! ನಿಜವಾಗ್ಲೂ ಹೇಳ್ತಿದ್ದೀರಾ? ರಾತ್ರೋರಾತ್ರಿ ಇಷ್ಟು ದೊಡ್ಡ ಬದಲಾವಣೆ ಹೆಂಗೆ ಆಯ್ತು ಅಂತ ನನ್ನ ಕಣ್ಣನ್ನೇ ನಂಬೋಕೆ ಆಗ್ತಿಲ್ಲ!",
    ),
    (
        "05_Fearful_Anxious",
        "fear",
        "ದಯವಿಟ್ಟು ಬೇಗ ಬನ್ನಿ, ಹೊರಗಡೆ ಜೋರು ಮಳೆ ಗಾಳಿ ಶುರುವಾಗಿದೆ ಮತ್ತೆ ಕರೆಂಟ್ ಕೂಡ ಹೋಯ್ತು, ನಂಗೆ ಇಲ್ಲಿ ಒಬ್ಬಳೇ ಇರೋಕೆ ತುಂಬಾ ಭಯ ಆಗ್ತಿದೆ!",
    ),
]

V5_SPEAKER_SIGNATURES = {
    "Nandini": "Nandini, a lively young Bangalore woman with a bright warm natural female voice:",
    "Bhavana": "Bhavana, a calm articulate Bangalore woman with a gentle clear natural female voice:",
    "Karthik": "Karthik, a young urban Kannada man with a crisp warm natural male baritone voice:",
    "Darshan": "Darshan, an animated expressive Kannada man with an engaging resonant male voice:",
}

V5_MODE_CLAUSES = {
    "natural": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "normal": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "expressive_conversational": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "conversational": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "fast": "at a slightly brisk, quickened lively conversational pace with sharp crisp word pronunciation",
    "energetic_storyteller": "at a slightly brisk, quickened lively storyteller pace with dynamic pitch and sharp crisp pronunciation",
    "slow": "at a slightly slower, unhurried, deliberate conversational pace with clear careful pronunciation",
    "casual_calm": "in a relaxed, calm, reassuring human conversational style with crisp pronunciation at an unhurried pace",
    "narration": "in a relaxed, calm, reassuring human conversational style with crisp pronunciation at an unhurried pace",
    "loud": "in a loud, raised, projected emphatic voice calling out clearly with strong energy and crisp pronunciation",
    "shout": "in a loud, raised, projected emphatic voice calling out clearly with strong energy and crisp pronunciation",
    "soft": "in a soft, gentle, quiet reassuring voice with clear pronunciation at a calm pace",
    "crisp_professional": "in a confident, natural everyday professional style with smooth human flow and razor-sharp pronunciation at a steady pace",
    "command": "in a confident, natural everyday professional style with smooth human flow and razor-sharp pronunciation at a steady pace",
    "news": "in a confident, natural everyday professional style with smooth human flow and razor-sharp pronunciation at a steady pace",
}

KN_NAME_MAP = {
    "Pranav": "ಪ್ರಣವ್",
    "Kavya": "ಕಾವ್ಯ",
    "Vikram": "ವಿಕ್ರಮ್",
    "Suresh": "ಸುರೇಶ್",
    "Anu": "ಅನು",
    "Chetan": "ಚೇತನ್",
    "Vidya": "ವಿದ್ಯಾ",
    "Nandini": "ನಂದಿನಿ",
    "Bhavana": "ಭಾವನಾ",
    "Karthik": "ಕಾರ್ತಿಕ್",
    "Darshan": "ದರ್ಶನ್",
}

TWO_SPEAKER_LOAN_CALL = [
    ("Suresh", "ನಮಸ್ಕಾರ ಮೇಡಂ, ನಾನು ಸುರೇಶ್ ಮಾತಾಡ್ತಿದ್ದೀನಿ ಕರ್ನಾಟಕ ಫೈನಾನ್ಸ್ ಬ್ಯಾಂಕ್ ಕಡೆಯಿಂದ. ಇವಾಗ ಮಾತಾಡೋಕೆ ಎರಡು ನಿಮಿಷ ಫ್ರೀ ಟೈಮ್ ಇದೆಯಾ ಮೇಡಂ?"),
    ("Anu", "ನಮಸ್ಕಾರ ಸುರೇಶ್ ಅವರೇ, ಹೌದು ಹೇಳಿ, ಏನು ವಿಷಯ ಅಂತ ತಿಳ್ಕೊಬಹುದಾ?"),
    ("Suresh", "ಮೇಡಂ ನಿಮ್ಮ ಬ್ಯಾಂಕ್ ಅಕೌಂಟ್ ಟ್ರಾನ್ಸಾಕ್ಷನ್ ಮತ್ತೆ ಕ್ರೆಡಿಟ್ ಸ್ಕೋರ್ ತುಂಬಾ ಚೆನ್ನಾಗಿರೋದ್ರಿಂದ ನಿಮಗೆ ಎಂಟು ಲಕ್ಷ ರೂಪಾಯಿವರೆಗೂ ಪ್ರೀ ಅಪ್ರೂವ್ಡ್ ಪರ್ಸನಲ್ ಲೋನ್ ಆಫರ್ ಬಂದಿದೆ."),
    ("Anu", "ಓ ಹೌದಾ! ಆಕ್ಚುವಲಿ ನಾನು ಮನೆ ಇಂಟೀರಿಯರ್ ಕೆಲಸಕ್ಕೆ ಒಂದು ಐದು ಲಕ್ಷ ಲೋನ್ ನೋಡ್ತಾ ಇದ್ದೆ. ಇದಕ್ಕೆ ಇಂಟರೆಸ್ಟ್ ರೇಟ್ ಮತ್ತೆ ಪ್ರೊಸೆಸಿಂಗ್ ಚಾರ್ಜಸ್ ಎಷ್ಟಾಗುತ್ತೆ?"),
    ("Suresh", "ಸೂಪರ್ ಮೇಡಂ! ನಿಮಗೆ ವರ್ಷಕ್ಕೆ ಕೇವಲ ಹತ್ತು ಪಾಯಿಂಟ್ ಐದು ಪರ್ಸೆಂಟ್ ಇಂಟರೆಸ್ಟ್ ರೇಟ್ ಸಿಗುತ್ತೆ, ಮತ್ತೆ ಆರು ತಿಂಗಳ ನಂತರ ಲೋನ್ ಕ್ಲೋಸ್ ಮಾಡಿದ್ರೆ ಜೀರೋ ಫೋರ್‌ಕ್ಲೋಶರ್ ಚಾರ್ಜಸ್ ಇರುತ್ತೆ."),
    ("Anu", "ಇದು ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ! ಹಾಗಾದ್ರೆ ಇದಕ್ಕೆ ಏನೆಲ್ಲಾ ಡಾಕ್ಯುಮೆಂಟ್ಸ್ ಬೇಕಾಗುತ್ತೆ, ಬ್ಯಾಂಕ್ ಬ್ರಾಂಚ್‌ಗೆ ಬರಬೇಕಾ?"),
    ("Suresh", "ಬ್ರಾಂಚ್‌ಗೆ ಬರೋ ಅವಶ್ಯಕತೇನೇ ಇಲ್ಲ ಮೇಡಂ! ಬರೀ ನಿಮ್ಮ ಪ್ಯಾನ್ ಕಾರ್ಡ್ ಮತ್ತೆ ಆಧಾರ್ ಒಟಿಪಿ ಮುಖಾಂತರ ಆನ್‌ಲೈನ್ ಕೆವೈಸಿ ಮಾಡಿದ್ರೆ ಸಾಕು, ಎರಡೇ ಗಂಟೆಯಲ್ಲಿ ಅಮೌಂಟ್ ನಿಮ್ಮ ಅಕೌಂಟ್‌ಗೆ ಜಮಾ ಆಗುತ್ತೆ."),
    ("Anu", "ಸರಿ ಸುರೇಶ್ ಅವರೇ, ನನ್ನ ವಾಟ್ಸಾಪ್ ನಂಬರ್‌ಗೆ ನಾಲ್ಕು ವರ್ಷದ ಇಎಂಐ ಡೀಟೇಲ್ಸ್ ಕಳಿಸಿ, ನಾನು ಇವತ್ತು ಸಂಜೆ ಚೆಕ್ ಮಾಡಿ ನಿಮಗೆ ಕನ್ಫರ್ಮ್ ಮಾಡ್ತೀನಿ."),
    ("Suresh", "ಖಂಡಿತ ಮೇಡಂ, ಇವಾಗ್ಲೇ ಕಳಿಸ್ತೀನಿ! ನಿಮ್ಮ ಅಮೂಲ್ಯವಾದ ಸಮಯ ಕೊಟ್ಟಿದ್ದಕ್ಕೆ ತುಂಬಾ ಧನ್ಯವಾದಗಳು ಮೇಡಂ, ಒಳ್ಳೆ ದಿನ ಆಗ್ಲಿ, ನಮಸ್ಕಾರ!"),
]

DYNAMIC_INFOTAINMENT_STORY = [
    "ನಿಮಗೆ ಗೊತ್ತಾ ಸ್ನೇಹಿತರೆ, ಇವತ್ತು ನಮ್ಮ ಬೆಂಗಳೂರಿನಲ್ಲಿ ನಡೆಯುತ್ತಿರುವ ಒಂದು ಹೊಸ ಟೆಕ್ನಾಲಜಿ ಬದಲಾವಣೆ ಇಡೀ ದೇಶದ ಗಮನ ಸೆಳೆಯುತ್ತಿದೆ! ನಾವು ದಿನಾ ಫೋನ್‌ನಲ್ಲಿ ಮಾತಾಡೋ ಭಾಷೆನೇ ಈಗ ಕಂಪ್ಯೂಟರ್ ಕೂಡ ಅಷ್ಟೇ ಸಹಜವಾಗಿ ಅರ್ಥ ಮಾಡಿಕೊಳ್ಳುತ್ತಿದೆ.",
    "ಆದರೆ ಇದರ ಹಿಂದೆ ಇರೋ ನಿಜವಾದ ಕಥೆ ಏನು ಗೊತ್ತಾ? ಮೊದಲೆಲ್ಲಾ ವಾಯ್ಸ್ ಟೆಕ್ನಾಲಜಿ ಅಂದ್ರೆ ಬರೀ ರೋಬೋಟ್ ತರಹ ಒಂದೇ ಸಮನೆ ಓದುತ್ತಿತ್ತು, ಅದರಲ್ಲಿ ಮನುಷ್ಯರ ಭಾವನೆ ಆಗಲಿ ಏರಿಳಿತ ಆಗಲಿ ಇರುತ್ತಿರಲಿಲ್ಲ.",
    "ಇಲ್ಲೇ ನೋಡಿ ನಿಜವಾದ ಟ್ವಿಸ್ಟ್ ಇರೋದು! ಇವಾಗ ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಎಷ್ಟು ಮುಂದುವರಿದಿದೆ ಅಂದ್ರೆ, ಎಲ್ಲಿ ನಿಲ್ಲಿಸಬೇಕು, ಎಲ್ಲಿ ಜೋರಾಗಿ ಹೇಳಬೇಕು ಮತ್ತೆ ಎಲ್ಲಿ ಸಮಾಧಾನವಾಗಿ ವಿವರಿಸಬೇಕು ಅನ್ನೋದನ್ನ ತಾನಾಗಿಯೇ ಗುರುತಿಸುತ್ತೆ!",
    "ಇದರಿಂದ ಮುಂದಿನ ದಿನಗಳಲ್ಲಿ ನಮ್ಮ ಹಳ್ಳಿಯಿಂದ ಹಿಡಿದು ಸಿಟಿಯವರೆಗೂ ಪ್ರತಿಯೊಬ್ಬರಿಗೂ ತಮ್ಮದೇ ಕನ್ನಡ ಭಾಷೆಯಲ್ಲಿ ಬ್ಯಾಂಕಿಂಗ್, ಶಿಕ್ಷಣ ಮತ್ತು ಆರೋಗ್ಯ ಸೇವೆಗಳು ಇನ್ನೂ ಸುಲಭವಾಗಿ ಸಿಗಲಿವೆ. ಮುಂದಿನ ವಿಶೇಷ ಸಂಚಿಕೆಯಲ್ಲಿ ಮತ್ತೆ ಸಿಗೋಣ, ನಮಸ್ಕಾರ!",
]

DEMO_SAMPLES = [
    (
        "01_local_spoken_kannada.wav",
        "conversational",
        "ಏನ್ ಮಚ್ಚಾ, ಇವತ್ತು ಸಂಜೆ ಫ್ರೀ ಇದ್ದೀಯಾ? ಬಾ ಕಾಫಿ ಕುಡ್ಕೊಂಡು ಸ್ವಲ್ಪ ಆರಾಮಾಗಿ ಮಾತಾಡೋಣ.",
    ),
    (
        "02_kanglish_mixed_script.wav",
        "conversational",
        "ಬ್ರೋ, ಇವತ್ತು client call ಸ್ವಲ್ಪ late ಆಗುತ್ತೆ, ನಾನು meeting ಮುಗಿಸಿ ಆಮೇಲೆ update ಮಾಡ್ತೀನಿ ಸರಿನಾ?",
    ),
    (
        "03_kanglish_kannada_script.wav",
        "command",
        "ಪ್ಲೀಸ್ ನನ್ನ ವಾಟ್ಸಾಪ್‌ಗೆ ಲೊಕೇಶನ್ ಶೇರ್ ಮಾಡು, ಇನ್ನ ಹತ್ತು ನಿಮಿಷದಲ್ಲಿ ಆಫೀಸ್ ರೀಚ್ ಆಗ್ತೀನಿ.",
    ),
    (
        "04_twisted_ottakshara_retroflex.wav",
        "narration",
        "ಸ್ವಚ್ಛಂದವಾಗಿ ಹಾರುವ ಹಕ್ಕಿಗಳ ಕಲರವ ಕೇಳಿ ಕೃಷ್ಣನ ಮನಸ್ಸಿಗೆ ಅತ್ಯಂತ ಉತ್ಸಾಹವಾಯಿತು, ಕಪ್ಪೆ ಕಪ್ಪು ಕುಪ್ಪಸ ಹಾಕಿ ಕುಪ್ಪಳಿಸಿತು.",
    ),
    (
        "05_expressive_happy_kannada.wav",
        "happy",
        "ವಾವ್ ಸೂಪರ್! ಕೊನೆಗೂ ನಮ್ಮ ಟೀಮ್ ಪ್ರಾಜೆಕ್ಟ್ ಸಕ್ಸಸ್ ಆಯ್ತು, ನಂಗೆ ತುಂಬಾನೇ ಖುಷಿ ಆಗ್ತಿದೆ ಕಣೋ!",
    ),
    (
        "06_standard_formal_kannada.wav",
        "news",
        "ಕರ್ನಾಟಕದಾದ್ಯಂತ ಇಂದು ತಂತ್ರಜ್ಞಾನ ಮತ್ತು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಕ್ಷೇತ್ರದಲ್ಲಿ ಹೊಸ ಸಂಶೋಧನೆಗಳು ವೇಗವಾಗಿ ನಡೆಯುತ್ತಿವೆ.",
    ),
]

LOAN_CALL_SCRIPT = [
    ("conversational", 1.15, "ನಮಸ್ಕಾರ ಸರ್, ನಾನು ಪ್ರಣವ್ ಮಾತಾಡ್ತಿರೋದು ಕರ್ನಾಟಕ ಫೈನಾನ್ಸ್ ಬ್ಯಾಂಕ್ ಕಡೆಯಿಂದ. ಇವಾಗ ಮಾತಾಡೋಕೆ ನಿಮಗೆ ಎರಡು ನಿಮಿಷ ಫ್ರೀ ಟೈಮ್ ಇದ್ಯಾ ಸರ್?"),
    ("happy", 0.45, "ಥ್ಯಾಂಕ್ ಯು ಸರ್! ಆಕ್ಚುವಲಿ ನಿಮ್ಮ ಬ್ಯಾಂಕ್ ಅಕೌಂಟ್ ಟ್ರಾನ್ಸಾಕ್ಷನ್ ಮತ್ತೆ ಕ್ರೆಡಿಟ್ ಪ್ರೊಫೈಲ್ ತುಂಬಾ ಚೆನ್ನಾಗಿರೋದ್ರಿಂದ, ನಿಮಗೆ ಒಂದು ಸ್ಪೆಷಲ್ ಪ್ರೀ ಅಪ್ರೂವ್ಡ್ ಪರ್ಸನಲ್ ಲೋನ್ ಆಫರ್ ಬಂದಿದೆ ಸರ್."),
    ("conversational", 1.10, "ಸರ್ ನೀವು ಸದ್ಯಕ್ಕೆ ಮನೆ ರಿನೋವೇಶನ್ ಆಗಿರಬಹುದು, ಬಿಸಿನೆಸ್ ನೀಡ್ಸ್ ಅಥವಾ ಏನಾದ್ರೂ ಪರ್ಸನಲ್ ಪ್ಲಾನ್ಸ್‌ಗೆ ಲೋನ್ ತಗೊಳ್ಳೋ ಯೋಚನೆ ಮಾಡ್ತಿದ್ದೀರಾ ಸರ್?"),
    ("conversational", 0.45, "ಓ ಸೂಪರ್ ಸರ್, ಖಂಡಿತವಾಗ್ಲೂ ಇದು ನಿಮಗೆ ಒಳ್ಳೆ ಟೈಮ್‌ನಲ್ಲಿ ಸಿಗ್ತಾ ಇರೋ ಆಫರ್ ಅಂತಾನೇ ಹೇಳಬಹುದು."),
    ("conversational", 0.50, "ಇದರಲ್ಲಿ ನಿಮಗೆ ಹತ್ತು ಲಕ್ಷ ರೂಪಾಯಿವರೆಗೂ ಯಾವುದೇ ಸೆಕ್ಯೂರಿಟಿ ಅಥವಾ ಕೊಲ್ಯಾಟರಲ್ ಇಲ್ದೇನೆ ಇನ್‌ಸ್ಟಂಟ್ ಆಗಿ ಲೋನ್ ಸಿಗುತ್ತೆ ಸರ್."),
    ("conversational", 1.15, "ಸರ್ ನಿಮಗೆ ಅಂದಾಜು ಎಷ್ಟು ಅಮೌಂಟ್ ಅವಶ್ಯಕತೆ ಇರಬಹುದು ಅಂತ ಹೇಳ್ತೀರಾ? ಒಂದು ಐದು ಲಕ್ಷ ಸಾಕಾಗುತ್ತಾ ಅಥವಾ ಎಂಟರಿಂದ ಹತ್ತು ಲಕ್ಷದವರೆಗೂ ನೋಡ್ತಿದ್ದೀರಾ ಸರ್?"),
    ("happy", 0.45, "ಸರಿ ಸರ್, ಏಳು ಲಕ್ಷ ಅಂದ್ರೆ ಆರಾಮಾಗಿ ಇವತ್ತೇ ಸ್ಯಾಂಕ್ಷನ್ ಮಾಡ್ಕೊಡ್ಬಹುದು ಸರ್, ನಿಮಗೆ ಎಲಿಜಿಬಿಲಿಟಿ ಕೂಡ ಫುಲ್ ಕ್ಲಿಯರ್ ಆಗಿದೆ."),
    ("conversational", 0.50, "ಇಂಟರೆಸ್ಟ್ ರೇಟ್ ಬಗ್ಗೆ ಹೇಳ್ಬೇಕಂದ್ರೆ ಸರ್, ನಿಮಗೆ ವರ್ಷಕ್ಕೆ ಕೇವಲ ಹತ್ತು ಪಾಯಿಂಟ್ ಐದು ಪರ್ಸೆಂಟ್ ಇಂದ ಸ್ಟಾರ್ಟ್ ಆಗುತ್ತೆ, ಮಾರ್ಕೆಟ್‌ನಲ್ಲಿ ಇದು ತುಂಬಾ ಕಡಿಮೆ ರೇಟ್ ಸರ್."),
    ("conversational", 1.15, "ಮತ್ತೆ ಇಎಂಐ ಕಟ್ಟೋಕೆ ನಿಮಗೆ ಎಷ್ಟು ವರ್ಷದ ಟೆನ್ಯೂರ್ ಕಂಫರ್ಟಬಲ್ ಆಗುತ್ತೆ ಸರ್? ಮೂರು ವರ್ಷ ಇಟ್ಕೊಳ್ಳೋಣವಾ ಅಥವಾ ಐದು ವರ್ಷದ ಪ್ಲಾನ್ ನೋಡೋಣವಾ?"),
    ("conversational", 0.45, "ಹೌದು ಸರ್, ನಾಲ್ಕು ವರ್ಷ ಇಟ್ಕೊಂಡ್ರೆ ನಿಮಗೆ ಮಂತ್ಲಿ ಇಎಂಐ ಕೂಡ ತುಂಬಾನೇ ಕಡಿಮೆ ಬರುತ್ತೆ, ಸ್ಯಾಲರಿ ಮ್ಯಾನೇಜ್ ಮಾಡೋಕೂ ಈಸಿ ಆಗುತ್ತೆ."),
    ("conversational", 1.10, "ಆಮೇಲೆ ನೀವು ಕೇಳಿದ್ರಲ್ಲ ಸರ್ ಹಿಡನ್ ಚಾರ್ಜಸ್ ಏನಾದ್ರೂ ಇರುತ್ತಾ ಅಂತ? ಇಲ್ಲ ಸರ್, ಇದರಲ್ಲಿ ಜೀರೋ ಫೋರ್‌ಕ್ಲೋಶರ್ ಚಾರ್ಜಸ್ ಇರುತ್ತೆ."),
    ("conversational", 0.50, "ನೀವು ಆರು ತಿಂಗಳ ನಂತರ ಯಾವಾಗ ಬೇಕಾದ್ರೂ ಎಕ್ಸ್ಟ್ರಾ ಅಮೌಂಟ್ ಕಟ್ಟಿ ಲೋನ್ ಕ್ಲೋಸ್ ಮಾಡಿದ್ರೆ ಒಂದು ರೂಪಾಯಿ ಕೂಡ ಪೆನಾಲ್ಟಿ ಬೀಳಲ್ಲ ಸರ್, ಮತ್ತೆ ಪ್ರೊಸೆಸಿಂಗ್ ಫೀಸ್‌ನಲ್ಲೂ ಐವತ್ತು ಪರ್ಸೆಂಟ್ ಡಿಸ್ಕೌಂಟ್ ಕೊಡ್ತಿದ್ದೀವಿ."),
    ("conversational", 1.15, "ಸರ್ ವೆರಿಫಿಕೇಶನ್‌ಗೋಸ್ಕರ ಒಂದು ಸಣ್ಣ ಪ್ರಶ್ನೆ, ನಿಮ್ಮ ಮಂತ್ಲಿ ಸ್ಯಾಲರಿ ಇವಾಗ ಯಾವ ಬ್ಯಾಂಕ್ ಅಕೌಂಟ್‌ಗೆ ಕ್ರೆಡಿಟ್ ಆಗ್ತಿದೆ ಮತ್ತೆ ಪ್ಯಾನ್ ಕಾರ್ಡ್ ರೆಡಿ ಇದ್ಯಾ ಸರ್?"),
    ("happy", 0.45, "ಪರ್ಫೆಕ್ಟ್ ಸರ್! ಇದಕ್ಕೆ ಫಿಸಿಕಲ್ ಡಾಕ್ಯುಮೆಂಟ್ಸ್ ಏನೂ ಕೊಡೋ ಬೇಕಾಗಿಲ್ಲ, ಬರೀ ಪ್ಯಾನ್ ಕಾರ್ಡ್ ಮತ್ತೆ ಆಧಾರ್ ಒಟಿಪಿ ಮುಖಾಂತರ ಆನ್‌ಲೈನ್ ಕೆವೈಸಿ ಮಾಡಿದ್ರೆ ಸಾಕು, ಎರಡೇ ಗಂಟೇಲಿ ಅಮೌಂಟ್ ನಿಮ್ಮ ಅಕೌಂಟ್‌ಗೆ ಕ್ರೆಡಿಟ್ ಆಗುತ್ತೆ."),
    ("conversational", 0.45, "ನಾನು ಇವಾಗ್ಲೇ ನಿಮ್ಮ ವಾಟ್ಸಾಪ್ ನಂಬರ್‌ಗೆ ಕಂಪ್ಲೀಟ್ ಇಎಂಐ ಚಾರ್ಟ್ ಮತ್ತೆ ಅಫೀಷಿಯಲ್ ಅಪ್ಲಿಕೇಶನ್ ಲಿಂಕ್ ಕಳಿಸ್ತಾ ಇದ್ದೀನಿ ಸರ್, ನೀವು ಒಂದು ಸಲ ಚೆಕ್ ಮಾಡ್ಕೊಳ್ಳಿ."),
    ("happy", 0.30, "ನಿಮಗೆ ಯಾವ ಟೈಮ್ ಓಕೆ ಅಂತ ಮೆಸೇಜ್ ಮಾಡಿದ್ರೆ ನಾನೇ ಕಾಲ್ ಬ್ಯಾಕ್ ಮಾಡಿ ಸ್ಟೆಪ್ ಬೈ ಸ್ಟೆಪ್ ಪ್ರೋಸೆಸ್ ಕಂಪ್ಲೀಟ್ ಮಾಡ್ಕೊಡ್ತೀನಿ ಸರ್. ನಿಮ್ಮ ಅಮೂಲ್ಯವಾದ ಸಮಯ ಕೊಟ್ಟಿದ್ದಕ್ಕೆ ತುಂಬಾ ಧನ್ಯವಾದಗಳು ಸರ್, ಒಳ್ಳೆ ದಿನ ಆಗ್ಲಿ, ನಮಸ್ಕಾರ!"),
]
