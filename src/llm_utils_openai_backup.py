"""Utility wrapper for OpenAI LLM calls.
Requires env var OPENAI_API_KEY.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import List

import openai
from dotenv import load_dotenv, find_dotenv
from pathlib import Path

# Load .env file from current directory
env_file = Path(__file__).parent.parent / ".env"
if env_file.exists():
    load_dotenv(env_file, override=True)
    print(f"DEBUG: Loaded .env from {env_file}")
else:
    print(f"DEBUG: .env not found at {env_file}")

print(f"DEBUG: API key loaded: {bool(os.getenv('OPENAI_API_KEY'))}")
print(f"DEBUG: Raw API key value: '{os.getenv('OPENAI_API_KEY')}'")
print(f"DEBUG: Base URL: '{os.getenv('OPENAI_BASE_URL')}')")


def _get_client() -> openai.OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    
    # Direct fallback read if still empty
    if not api_key:
        env_file = Path(__file__).parent.parent / ".env"
        if env_file.exists():
            content = env_file.read_text(encoding="utf-8")
            print(f"DEBUG: .env content: {repr(content)}")
            for line in content.splitlines():
                line = line.strip()
                if line.startswith("OPENAI_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    os.environ["OPENAI_API_KEY"] = api_key
                    print(f"DEBUG: Manually loaded API key: {api_key[:10]}...")
                    break
        
        # Also try base_url
        if not base_url or base_url == "https://api.openai.com/v1":
            if env_file.exists():
                content = env_file.read_text(encoding="utf-8")
                for line in content.splitlines():
                    line = line.strip()
                    if line.startswith("OPENAI_BASE_URL="):
                        base_url = line.split("=", 1)[1].strip().strip('"').strip("'")
                        os.environ["OPENAI_BASE_URL"] = base_url
                        break
                    
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not found in .env file")
    
    # Sửa dòng này để thêm base_url
    return openai.OpenAI(
        api_key=api_key,
        base_url=base_url  # Thêm parameter này
    )




def answer_question(question: str) -> str:
    """Dummy placeholder for VQA answer generation (to be improved)."""
    client = _get_client()
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": question},
        ],
        temperature=0.3,
        max_tokens=10,
    )
    return resp.choices[0].message.content.strip()

def translate_to_en(text: str) -> str:
    """Translate arbitrary language to concise English using LLM, fallback identity."""
    client = _get_client()
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Translate the user input to English only, no extra words."},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
            max_tokens=60,
        )
        print(resp.choices[0].message.content.strip())
        return resp.choices[0].message.content.strip()
    except Exception:
        # offline / error – return original
        return text

__all__ = ["answer_question", "translate_to_en"]
