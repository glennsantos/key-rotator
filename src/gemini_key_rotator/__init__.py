"""
Gemini Key Rotator - Automatic API key rotation on rate limits.

Usage:
    from gemini_key_rotator import GeminiKeyManager

    # Create manager (no singleton by default)
    manager = GeminiKeyManager()

    # Or use singleton pattern
    manager = GeminiKeyManager.get_instance()

    # Call with automatic retry and key rotation
    result = manager.call_with_model_retry(
        'gemini-2.5-flash',
        lambda model: model.generate_content(prompt).text
    )
"""

from .manager import GeminiKeyManager, LogLevel

__version__ = "0.1.0"
__all__ = ["GeminiKeyManager", "LogLevel"]
