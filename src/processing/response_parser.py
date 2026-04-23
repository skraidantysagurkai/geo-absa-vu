from __future__ import annotations

import ast
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def load_response(response: str, response_processor=None) -> list[Any]:
    if response_processor is not None:
        try:
            result = response_processor._clean_markdown_json(response)
            result = response_processor._turn_response_to_dict(result)
            return result
        except Exception:
            pass
    try:
        return json.loads(response)
    except Exception:
        try:
            return ast.literal_eval(response)
        except Exception as e:
            logger.warning(f"Error processing response: {e}")
            return []


def format_entry(entry: dict) -> dict | None:
    try:
        aspect = entry["aspect"]
        opinion_text = entry["opinion"]

        if aspect in opinion_text:
            return entry
        elif len(aspect.split()) > 4:
            return None
        elif len(split_aspect := aspect.split()) > 1:
            for part in split_aspect:
                if part in opinion_text:
                    entry["aspect"] = part
                    return entry
        entry["opinion"] = f"{aspect} {opinion_text}"
        return entry
    except Exception:
        return None


def default_serializer(obj: Any) -> Any:
    if isinstance(obj, set):
        return list(obj)
    raise TypeError(f"Type not serializable: {type(obj)}")
