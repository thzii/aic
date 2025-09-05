"""Utility wrapper for Ollama local LLM calls.
Thay thế OpenAI API bằng Ollama chạy local.
"""
from __future__ import annotations

import os
from dotenv import load_dotenv
import json
import requests
from functools import lru_cache
from typing import List, Dict, Any
from pathlib import Path

# Load .env so that OLLAMA_* vars in the file affect runtime before reading them
load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env", override=True)

# Ollama configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:8b")
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "llava:7b")

print(f"DEBUG: Ollama Base URL: {OLLAMA_BASE_URL}")
print(f"DEBUG: Chat Model: {OLLAMA_CHAT_MODEL}")
print(f"DEBUG: Vision Model: {OLLAMA_VISION_MODEL}")


def _call_ollama_chat(model: str, messages: List[Dict], temperature: float = 0.3, max_tokens: int = 100) -> str:
    """Core function to call Ollama chat API."""
    
    # Convert OpenAI-style messages to Ollama format
    prompt = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        
        if role == "system":
            prompt += f"System: {content}\n\n"
        elif role == "user":
            prompt += f"User: {content}\n\n"
        elif role == "assistant":
            prompt += f"Assistant: {content}\n\n"
    
    prompt += "Assistant: "
    
    # Ollama API call
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
    }
    
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=120
        )
        response.raise_for_status()
        
        result = response.json()
        return result.get("response", "").strip()
        
    except Exception as e:
        print(f"ERROR: Ollama API call failed: {e}")
        # Fallback response
        if "translate" in prompt.lower():
            return messages[-1]["content"]  # Return original text
        else:
            return "Xin lỗi, tôi không thể trả lời câu hỏi này lúc này."


def answer_question(question: str) -> str:
    """Answer question using Ollama local model."""
    try:
        return _call_ollama_chat(
            model=OLLAMA_CHAT_MODEL,
            messages=[
                {"role": "system", "content": "You are an intelligent AI assistant. Answer questions concisely and accurately."},
                {"role": "user", "content": question},
            ],
            temperature=0.3,
            max_tokens=50
        )
    except Exception as e:
        print(f"ERROR in answer_question: {e}")
        return "Không thể trả lời câu hỏi này."


def translate_to_en(text: str) -> str:
    """Translate arbitrary language to concise English using Ollama. Splits long texts to avoid truncation."""
    try:
        # If text is very long, translate in chunks then join
        if len(text.split()) > 160:
            parts = []
            sentences = text.split('.')
            current = ''
            for sent in sentences:
                if len((current + sent).split()) > 150:
                    if current.strip():
                        parts.append(current.strip())
                    current = ''
                current += sent + '.'
            if current.strip():
                parts.append(current.strip())
            
            # Prevent recursive calls - translate each part directly
            translations = []
            for part in parts:
                if part.strip():
                    chunk_result = _call_ollama_chat(
                        model=OLLAMA_CHAT_MODEL,
                        messages=[
                            {"role": "system", "content": "You are a professional translator. Translate the following text to English, sentence-by-sentence, preserving all information and not omitting any part. Output ONLY the full English translation without additional commentary."},
                            {"role": "user", "content": part},
                        ],
                        temperature=0.0,
                        max_tokens=200
                    )
                    translations.append(chunk_result)
            return ' '.join(translations)

        result = _call_ollama_chat(
            model=OLLAMA_CHAT_MODEL,
            messages=[
                {"role": "system", "content": "You are a professional translator. Translate the following text to English, sentence-by-sentence, preserving all information and not omitting any part. Output ONLY the full English translation without additional commentary."},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
            max_tokens=200
        )
        # print(f"Translation: {text} -> {result}")  # Remove spam
        return result
    except Exception as e:
        print(f"ERROR in translate_to_en: {e}")
        # Fallback: return original text
        return text


def check_ollama_status() -> bool:
    """Check if Ollama server is running and models are available."""
    try:
        # Check server status
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code != 200:
            return False
            
        models = response.json().get("models", [])
        model_names = [model["name"] for model in models]
        
        # Check if required models are available
        chat_available = any(OLLAMA_CHAT_MODEL in name for name in model_names)
        
        print(f"Available models: {model_names}")
        print(f"Chat model ({OLLAMA_CHAT_MODEL}) available: {chat_available}")
        
        return chat_available
        
    except Exception as e:
        print(f"ERROR checking Ollama status: {e}")
        return False


# Compatibility layer - tạo mock OpenAI client
class OllamaOpenAIClient:
    """Mock OpenAI client that routes to Ollama."""
    
    def __init__(self):
        self.chat = OllamaChatCompletions()


class OllamaChatCompletions:
    """Mock chat completions that use Ollama."""
    
    def create(self, model: str, messages: List[Dict], temperature: float = 0.3, max_tokens: int = 100, **kwargs):
        """Mock OpenAI chat completion using Ollama."""
        
        # For vision models, handle image content
        has_images = False
        text_content = ""
        
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                for item in content:
                    if item.get("type") == "text":
                        text_content += item.get("text", "") + " "
                    elif item.get("type") == "image_url":
                        has_images = True
                        # Note: Ollama vision implementation tôi simplify
                        text_content += "[IMAGE ANALYSIS NOT AVAILABLE IN OLLAMA VERSION] "
            else:
                text_content += str(content) + " "
        
        # Update messages for Ollama
        simplified_messages = []
        for msg in messages:
            simplified_messages.append({
                "role": msg["role"],
                "content": text_content if msg == messages[-1] else msg.get("content", "")
            })
        
        response_text = _call_ollama_chat(OLLAMA_CHAT_MODEL, simplified_messages, temperature, max_tokens)
        
        # Return mock response in OpenAI format
        return MockResponse(response_text)


class MockResponse:
    """Mock OpenAI response object."""
    
    def __init__(self, content: str):
        self.choices = [MockChoice(content)]


class MockChoice:
    """Mock OpenAI choice object."""
    
    def __init__(self, content: str):
        self.message = MockMessage(content)


class MockMessage:
    """Mock OpenAI message object."""
    
    def __init__(self, content: str):
        self.content = content


def _get_client():
    """Compatibility function - returns Ollama client instead of OpenAI."""
    return OllamaOpenAIClient()


__all__ = ["answer_question", "translate_to_en", "check_ollama_status", "_get_client"]