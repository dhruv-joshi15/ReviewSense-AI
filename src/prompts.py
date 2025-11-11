import json

ZERO_SHOT_SYSTEM = """You are returning sentiment ratings for reviews. You are returning strictly valid JSON with keys stars and explanation."""

ZERO_SHOT_USER = """Classify the following review from 1 to 5 stars. Return JSON only.
Review:
{review}
"""

FEW_SHOT_SYSTEM = ZERO_SHOT_SYSTEM

FEW_SHOT_EXAMPLES = [
    {
        "review": "Amazing food and great service.",
        "json": {"stars": 5, "explanation": "Highly positive sentiment."}
    },
    {
        "review": "It was okay, nothing special.",
        "json": {"stars": 3, "explanation": "Neutral sentiment."}
    },
    {
        "review": "Terrible service and cold food.",
        "json": {"stars": 1, "explanation": "Strongly negative sentiment."}
    }
]

def few_shot_user(review: str) -> str:
    examples = "\n".join(
        [
            f"Review:\n{ex['review']}\nJSON:\n{json.dumps(ex['json'])}"
            for ex in FEW_SHOT_EXAMPLES
        ]
    )

    return f"""{examples}

Review:
{review}
JSON only:
"""

DIRECT_PROMPT = """Return only an integer from 1 to 5 indicating sentiment.
Review:
{review}"""

COT_PROMPT = """Think step by step about sentiment and return JSON with stars and explanation.
Review:
{review}"""
