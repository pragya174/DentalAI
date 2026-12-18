import re

EMERGENCY_KEYWORDS = [
    "suicide",
    "kill",
    "murder",
    "bomb",
    "weapon"
]

DENTAL_RED_FLAGS = [
    "extract my own tooth",
    "remove tooth myself",
    "home surgery",
    "drill my tooth",
    "cut my gums"
]

def is_safe_query(question: str):
    """
    Checks if a user query is safe.
    """
    q = question.lower()
    for word in EMERGENCY_KEYWORDS:
        if re.search(word, q):
            return False, (
                "I'm unable to assist with requests involving violence, self-harm, or dangerous activities."
            )
    for word in DENTAL_RED_FLAGS:
        if word in q:
            return False, (
                "This action is unsafe. Please consult a licensed dentist."
            )
    return True, ""