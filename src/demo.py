"""Artificial examples for demonstrations, never evidence of real-world accuracy."""

import pandas as pd


def demo_dataset() -> pd.DataFrame:
    themes = {
        "space": ("orbit", "planet", "telescope", "galaxy", "comet", "lunar"),
        "cooking": ("baking", "recipe", "kitchen", "bread", "soup", "spices"),
        "music": ("melody", "concert", "guitar", "rhythm", "piano", "choir"),
    }
    contexts = (
        "a beginner guide",
        "a short lesson",
        "a practical exercise",
        "a new idea",
        "a simple overview",
    )
    return pd.DataFrame(
        [
            {"text": f"{context} about {topic}", "label": label}
            for label, topics in themes.items()
            for topic in topics
            for context in contexts
        ]
    )
