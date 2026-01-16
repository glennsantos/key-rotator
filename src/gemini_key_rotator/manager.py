"""Core GeminiKeyManager implementation."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from enum import Enum
from typing import Any, Callable, List, Optional, TypeVar

from dotenv import load_dotenv

# Try to import google.generativeai
try:
    from google import generativeai as genai

    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    genai = None  # type: ignore[assignment]

T = TypeVar("T")

RATE_LIMIT_PATTERNS = [
    "rate limit",
    "quota exceeded",
    "resource exhausted",
    "too many requests",
    "429",
    "RESOURCE_EXHAUSTED",
    "ResourceExhausted",
]


class LogLevel(Enum):
    """Logging verbosity levels."""

    SILENT = 0
    ERROR = 1
    WARN = 2
    INFO = 3
    DEBUG = 4


class GeminiKeyManager:
    """Manages multiple Gemini API keys with automatic rotation on rate limits."""

    _instance: Optional[GeminiKeyManager] = None
    _logger: logging.Logger = logging.getLogger("gemini_key_rotator")

    def __init__(
        self,
        *,
        start_key_index: Optional[int] = None,
        auto_rotate: bool = True,
        log_level: LogLevel = LogLevel.INFO,
        keys: Optional[List[str]] = None,
    ) -> None:
        """Initialize the key manager.

        Args:
            start_key_index: Optional 1-based index of key to start with
            auto_rotate: Whether to automatically rotate keys on rate limit
            log_level: Logging verbosity (SILENT, ERROR, WARN, INFO, DEBUG)
            keys: Optional list of API keys (if not provided, loads from env)
        """
        self._keys: List[str] = []
        self._current_index: int = 0
        self._auto_rotate: bool = auto_rotate
        self._log_level: LogLevel = log_level

        if keys:
            self._keys = list(keys)
        else:
            self._load_keys()

        if start_key_index is not None:
            self.set_key_index(start_key_index)

    @classmethod
    def get_instance(cls, **kwargs: Any) -> GeminiKeyManager:
        """Get or create singleton instance (opt-in singleton pattern)."""
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance."""
        cls._instance = None

    def _log(self, level: LogLevel, msg: str) -> None:
        """Log a message if level is enabled."""
        if level.value <= self._log_level.value:
            log_map = {
                LogLevel.ERROR: self._logger.error,
                LogLevel.WARN: self._logger.warning,
                LogLevel.INFO: self._logger.info,
                LogLevel.DEBUG: self._logger.debug,
            }
            if level in log_map:
                log_map[level](msg)

    def _load_keys(self) -> None:
        """Load all Gemini API keys from environment."""
        load_dotenv()

        numbered_keys = []
        for i in range(1, 100):
            key = os.getenv(f"GEMINI_API_KEY_{i}")
            if key:
                numbered_keys.append(key)
            elif i > 20:
                break

        if numbered_keys:
            self._keys = numbered_keys
        else:
            single_key = os.getenv("GEMINI_API_KEY")
            if single_key:
                self._keys = [single_key]

        if not self._keys:
            self._log(LogLevel.WARN, "No Gemini API keys found in environment")

    def _key_preview(self, key: Optional[str]) -> str:
        """Get a safe preview of an API key."""
        if not key or len(key) < 15:
            return key[:10] if key else "None"
        return f"{key[:10]}...{key[-4:]}"

    def get_key(self) -> Optional[str]:
        """Get the current active API key."""
        if not self._keys:
            return None
        return self._keys[self._current_index]

    def rotate_key(self) -> Optional[str]:
        """Rotate to the next available API key."""
        if not self._keys:
            return None

        old_index = self._current_index
        self._current_index = (self._current_index + 1) % len(self._keys)
        new_key = self._keys[self._current_index]

        self._log(
            LogLevel.INFO,
            f"Rotated from key {old_index + 1} to key {self._current_index + 1} of {len(self._keys)}",
        )

        if GENAI_AVAILABLE and genai:
            genai.configure(api_key=new_key)
            self._log(LogLevel.DEBUG, "Reconfigured genai with new key")

        return new_key

    def configure_genai(self) -> bool:
        """Configure google.generativeai with the current key."""
        if not GENAI_AVAILABLE:
            self._log(LogLevel.WARN, "google.generativeai not available")
            return False

        key = self.get_key()
        if not key:
            return False

        genai.configure(api_key=key)
        return True

    def is_rate_limit_error(self, error: Exception) -> bool:
        """Check if an exception is a rate limit error."""
        error_str = str(error).lower()
        error_type = type(error).__name__.lower()

        for pattern in RATE_LIMIT_PATTERNS:
            if pattern.lower() in error_str or pattern.lower() in error_type:
                self._log(
                    LogLevel.DEBUG,
                    f"Rate limit on key {self._current_index + 1}: {error_type}",
                )
                return True

        self._log(LogLevel.DEBUG, f"Not a rate limit error: {error_type}")
        return False

    def call_with_retry(
        self,
        func: Callable[[], T],
        max_retries: Optional[int] = None,
        recreate_func: Optional[Callable[[], Callable[[], T]]] = None,
        enable_rotation: Optional[bool] = None,
    ) -> T:
        """Call a function with automatic key rotation on rate limits.

        Args:
            func: The function to call
            max_retries: Maximum number of keys to try (default: all keys)
            recreate_func: Function to recreate func after key rotation
            enable_rotation: Override auto_rotate setting for this call

        Returns:
            The result of the function call

        Raises:
            RuntimeError: If all keys fail
        """
        if max_retries is None:
            max_retries = len(self._keys) if self._keys else 1

        rotation_enabled = enable_rotation if enable_rotation is not None else self._auto_rotate

        keys_tried = 0
        last_error: Optional[Exception] = None
        current_func = func

        while keys_tried < max_retries:
            try:
                self._log(
                    LogLevel.DEBUG,
                    f"Attempting call with key {self._current_index + 1}",
                )
                return current_func()
            except Exception as e:
                last_error = e
                if self.is_rate_limit_error(e):
                    keys_tried += 1
                    if rotation_enabled and keys_tried < max_retries:
                        time.sleep(3)
                        self.rotate_key()
                        if recreate_func:
                            current_func = recreate_func()
                    else:
                        raise RuntimeError(
                            f"Rate limit exceeded (rotation {'disabled' if not rotation_enabled else 'exhausted'})"
                        ) from e
                else:
                    raise

        raise RuntimeError(f"All {max_retries} API keys exhausted") from last_error

    def call_with_model_retry(
        self,
        model_name: str,
        generate_func: Callable[[Any], T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """Call a Gemini model with automatic key rotation and model recreation.

        Args:
            model_name: Name of the Gemini model (e.g., 'gemini-2.5-flash')
            generate_func: Function that takes a model and returns result
            *args, **kwargs: Additional arguments passed to GenerativeModel

        Returns:
            The result of the function call

        Raises:
            RuntimeError: If all keys fail or genai not available
        """
        if not GENAI_AVAILABLE:
            raise RuntimeError("google.generativeai not available")

        max_retries = len(self._keys) if self._keys else 1
        keys_tried = 0
        last_error: Optional[Exception] = None

        while keys_tried < max_retries:
            try:
                current_key = self.get_key()
                genai.configure(api_key=current_key)
                self._log(
                    LogLevel.DEBUG,
                    f"Creating model with key {self._current_index + 1}",
                )

                model = genai.GenerativeModel(model_name, *args, **kwargs)
                return generate_func(model)
            except Exception as e:
                last_error = e
                if self.is_rate_limit_error(e):
                    keys_tried += 1
                    if keys_tried < max_retries:
                        time.sleep(3)
                        self.rotate_key()
                    else:
                        raise RuntimeError(f"All {max_retries} API keys exhausted") from e
                else:
                    raise

        raise RuntimeError(f"All {max_retries} API keys exhausted") from last_error

    async def call_with_model_retry_async(
        self,
        model_name: str,
        generate_func: Callable[[Any], T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """Async version of call_with_model_retry.

        Args:
            model_name: Name of the Gemini model
            generate_func: Async function that takes a model and returns result
            *args, **kwargs: Additional arguments passed to GenerativeModel

        Returns:
            The result of the function call

        Raises:
            RuntimeError: If all keys fail or genai not available
        """
        if not GENAI_AVAILABLE:
            raise RuntimeError("google.generativeai not available")

        max_retries = len(self._keys) if self._keys else 1
        keys_tried = 0
        last_error: Optional[Exception] = None

        while keys_tried < max_retries:
            try:
                current_key = self.get_key()
                genai.configure(api_key=current_key)
                self._log(
                    LogLevel.DEBUG,
                    f"Creating model with key {self._current_index + 1}",
                )

                model = genai.GenerativeModel(model_name, *args, **kwargs)
                result = generate_func(model)
                if asyncio.iscoroutine(result):
                    return await result
                return result
            except Exception as e:
                last_error = e
                if self.is_rate_limit_error(e):
                    keys_tried += 1
                    if keys_tried < max_retries:
                        await asyncio.sleep(3)
                        self.rotate_key()
                    else:
                        raise RuntimeError(f"All {max_retries} API keys exhausted") from e
                else:
                    raise

        raise RuntimeError(f"All {max_retries} API keys exhausted") from last_error

    @property
    def key_count(self) -> int:
        """Return the number of available keys."""
        return len(self._keys)

    @property
    def current_key_index(self) -> int:
        """Return the current key index (1-based)."""
        return self._current_index + 1

    def reset(self) -> None:
        """Reset to the first key."""
        self._current_index = 0

    def set_key_index(self, key_index: int) -> bool:
        """Set the current key by 1-based index.

        Args:
            key_index: 1-based index (e.g., 5 for GEMINI_API_KEY_5)

        Returns:
            True if key was set successfully
        """
        if not self._keys:
            self._log(LogLevel.WARN, "No API keys available")
            return False

        if key_index < 1 or key_index > len(self._keys):
            self._log(LogLevel.WARN, f"Key index {key_index} out of range (1-{len(self._keys)})")
            return False

        self._current_index = key_index - 1
        self._log(LogLevel.INFO, f"Set to key {key_index} of {len(self._keys)}")

        if GENAI_AVAILABLE and genai:
            genai.configure(api_key=self._keys[self._current_index])

        return True

    def set_custom_key(self, api_key: str) -> bool:
        """Add and set a custom API key.

        Args:
            api_key: The API key string to use

        Returns:
            True if key was set successfully
        """
        if not api_key or not api_key.strip():
            self._log(LogLevel.WARN, "Empty API key provided")
            return False

        self._keys.append(api_key.strip())
        self._current_index = len(self._keys) - 1
        self._log(LogLevel.INFO, f"Set custom key (key {self._current_index + 1} of {len(self._keys)})")

        if GENAI_AVAILABLE and genai:
            genai.configure(api_key=api_key.strip())

        return True
