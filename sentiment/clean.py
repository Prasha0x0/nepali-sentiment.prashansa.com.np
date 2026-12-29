import re
import unicodedata

import emoji

# Emoji names from the emoji library, written like in the dataset ("smiling_face_with_heart-eyes" -> "smiling_face_with_hearteyes").
EMOJI_NAMES = sorted(
    {
        info["en"].strip(":").lower().replace("-", "")
        for info in emoji.EMOJI_DATA.values()
    },
    key=lambda name: (len(name), name),
    reverse=True,
)
# Use only names with "_" (two or more words), so that normal words such as "ok" or "on" are not split.
EMOJI_NAMES = [
    name for name in EMOJI_NAMES if "_" in name and re.fullmatch(r"[a-z_]+", name)
]
EMOJI_RE = re.compile("(" + "|".join(map(re.escape, EMOJI_NAMES)) + ")")

URL_RE = re.compile(r"https?://\S+|www\.\S+")
DIGIT_RE = re.compile(r"[0-9०-९]+")
# Keep Devanagari letters and signs, a-z and "_" only. The danda (U+0964, U+0965) and digits are removed.
NOT_ALLOWED_RE = re.compile(r"[^ऀ-ॣ॰-ॿa-z_\s]")
LONE_UNDERSCORE_RE = re.compile(r"(?<![a-z])_+|_+(?![a-z])")
SPACES_RE = re.compile(r"\s+")


def clean_text(text):
    text = str(text).replace("[सम्पर्क]", " ")
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("‌", "").replace("‍", "")
    text = text.replace("ाे", "ो")  # ा + े -> ो
    text = text.replace("ाै", "ौ")  # ा + ै -> ौ
    text = text.replace("अा", "आ")  # अ + ा -> आ
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = EMOJI_RE.sub(r" \1 ", text)
    text = DIGIT_RE.sub(" ", text)
    text = NOT_ALLOWED_RE.sub(" ", text)
    text = LONE_UNDERSCORE_RE.sub(" ", text)
    return SPACES_RE.sub(" ", text).strip()
