import json
import random

# -----------------------------
# Templates for user inputs
# -----------------------------
user_templates = [
    "ನಾನು {} ಆಗಿದ್ದೇನೆ",  # I am feeling ...
    "ನನಗೆ {} ಅನುಭವವಾಗುತ್ತಿದೆ",  # I am experiencing ...
    "{} ಆಗಿರುವುದು ನನಗೆ ತೊಂದರೆ ಕೊಡುತ್ತಿದೆ",  # Feeling ... is troubling me
    "ನಾನು ಇಂದು {} ಆಗಿದ್ದೇನೆ",  # Today I feel ...
    "ನನ್ನ ಮನಸ್ಸು {} ಆಗಿದೆ"  # My mind is ...
]

# Emotion words / feelings
feelings = [
    "ಒಂಟಿತನ", "ದುಃಖ", "ಅತಿಹೆಚ್ಚಿನ ಒತ್ತಡ", "ಕೋಪ", "ಭಯ", "ಚಿಂತೆ", 
    "ಆನಂದ", "ಸಂತೋಷ", "ಅಸಹಾಯಕತೆ", "ನಿರಾಸೆ", "ಆಶ್ಚರ್ಯ", "ಆತಂಕ"
]

# -----------------------------
# Templates for supporter responses
# -----------------------------
response_templates = [
    "ನಾನು ನಿಮ್ಮ {} ಭಾವನೆಗಳನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳುತ್ತೇನೆ. ನೀವು ಹಂಚಿಕೊಳ್ಳಲು ಬಯಸುವಿರಾ?",
    "ನಿಮ್ಮ {} ನನಗೆ ತಿಳಿದಿದೆ. ನೀವು ಇನ್ನಷ್ಟು ವಿವರಿಸಲು ಇಚ್ಛಿಸುತ್ತೀರಾ?",
    "ನಿಮ್ಮ {} ಸಹಜವಾಗಿದೆ. ನಾನು ಕೇಳುತ್ತಿದ್ದೇನೆ, ನೀವು ಹಂಚಿಕೊಳ್ಳಬಹುದು.",
    "ನಿಮ್ಮ {} ಭಾವನೆಗಳನ್ನು ನಾನು ಗುರುತಿಸುತ್ತೇನೆ. ನೀವು ತಿಳಿಸಲು ಹಿಂಜರಿಯಬೇಡಿ.",
    "ನಿಮ್ಮ {} ಭಾವನೆಗಳನ್ನು ಹಂಚಿಕೊಳ್ಳುವುದು ಧೈರ್ಯದ ಚಿಹ್ನೆ. ನಾನು ನಿಮ್ಮೊಡನೆ ಇದ್ದೇನೆ."
]

# -----------------------------
# Generate dataset
# -----------------------------
dataset = []

for _ in range(300):
    feeling = random.choice(feelings)
    user_template = random.choice(user_templates)
    response_template = random.choice(response_templates)

    user_input = user_template.format(feeling)
    supporter_response = response_template.format(feeling)

    dataset.append({
        "user_input": user_input,
        "supporter_response": supporter_response
    })

# -----------------------------
# Save to JSON
# -----------------------------
with open("kannada_empathy_dataset.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print(f"Generated {len(dataset)} Kannada empathetic dialogue pairs in 'kannada_empathy_dataset.json'.")
