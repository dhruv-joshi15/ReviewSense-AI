import json
import re

def try_parse_json(s: str):
    try:
        return True, json.loads(s)
    except:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            try:
                return True, json.loads(m.group(0))
            except:
                return False, None
        return False, None

def validate_schema(data: dict) -> bool:
    if not isinstance(data, dict):
        return False
    if "stars" not in data or "explanation" not in data:
        return False
    if not isinstance(data["stars"], int):
        return False
    if data["stars"] < 1 or data["stars"] > 5:
        return False
    if not isinstance(data["explanation"], str):
        return False
    return True
