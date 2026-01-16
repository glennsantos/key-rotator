"""Tests for GeminiKeyManager."""

import os
import time
from unittest.mock import MagicMock, patch

import pytest

from gemini_key_rotator import GeminiKeyManager, LogLevel


@pytest.fixture
def sample_keys():
    """Sample API keys for testing."""
    return [
        "AIzaSyAOUYWFy8YTmqT5Mt11l_aE8zYBIjN-BV4",
        "AIzaSyBdmd0PtmaBCUv8SURBI8-lTRVTjHx7eYk",
        "AIzaSyBXprhmbeq8tKy0bSagk1pkFyFksfcNUpI",
    ]


@pytest.fixture
def manager(sample_keys):
    """Create a manager with sample keys."""
    return GeminiKeyManager(keys=sample_keys, log_level=LogLevel.SILENT)


@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset singleton before each test."""
    GeminiKeyManager.reset_instance()
    yield
    GeminiKeyManager.reset_instance()


class TestInitialization:
    """Test manager initialization."""

    def test_init_with_keys(self, sample_keys):
        """Test initialization with provided keys."""
        manager = GeminiKeyManager(keys=sample_keys)
        assert manager.key_count == 3
        assert manager.current_key_index == 1
        assert manager.get_key() == sample_keys[0]

    def test_init_with_start_index(self, sample_keys):
        """Test initialization with custom start index."""
        manager = GeminiKeyManager(keys=sample_keys, start_key_index=2)
        assert manager.current_key_index == 2
        assert manager.get_key() == sample_keys[1]

    def test_init_from_env(self):
        """Test loading keys from environment."""
        with patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY_1": "key1",
                "GEMINI_API_KEY_2": "key2",
                "GEMINI_API_KEY_3": "key3",
            },
        ):
            manager = GeminiKeyManager()
            assert manager.key_count == 3
            assert manager.get_key() == "key1"

    def test_init_from_env_single_key(self):
        """Test loading single key from GEMINI_API_KEY."""
        with patch("gemini_key_rotator.manager.load_dotenv"):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "single_key"}, clear=True):
                manager = GeminiKeyManager()
                assert manager.key_count == 1
                assert manager.get_key() == "single_key"

    def test_init_no_keys(self):
        """Test initialization with no keys."""
        with patch("gemini_key_rotator.manager.load_dotenv"):
            with patch.dict(os.environ, {}, clear=True):
                manager = GeminiKeyManager()
                assert manager.key_count == 0
                assert manager.get_key() is None


class TestKeyRotation:
    """Test key rotation functionality."""

    def test_rotate_key(self, manager, sample_keys):
        """Test basic key rotation."""
        assert manager.get_key() == sample_keys[0]
        
        manager.rotate_key()
        assert manager.get_key() == sample_keys[1]
        assert manager.current_key_index == 2
        
        manager.rotate_key()
        assert manager.get_key() == sample_keys[2]
        assert manager.current_key_index == 3

    def test_rotate_key_wraps_around(self, manager, sample_keys):
        """Test that rotation wraps around to first key."""
        manager.rotate_key()
        manager.rotate_key()
        manager.rotate_key()
        
        assert manager.get_key() == sample_keys[0]
        assert manager.current_key_index == 1

    def test_rotate_key_no_keys(self):
        """Test rotation with no keys."""
        with patch("gemini_key_rotator.manager.load_dotenv"):
            with patch.dict(os.environ, {}, clear=True):
                manager = GeminiKeyManager()
                assert manager.rotate_key() is None


class TestKeyManagement:
    """Test key management methods."""

    def test_set_key_index(self, manager, sample_keys):
        """Test setting key by index."""
        assert manager.set_key_index(3)
        assert manager.get_key() == sample_keys[2]
        assert manager.current_key_index == 3

    def test_set_key_index_invalid(self, manager):
        """Test setting invalid key index."""
        assert not manager.set_key_index(0)
        assert not manager.set_key_index(10)
        assert manager.current_key_index == 1

    def test_set_custom_key(self, manager):
        """Test adding custom key."""
        custom_key = "AIzaSyCustomKey123"
        assert manager.set_custom_key(custom_key)
        assert manager.key_count == 4
        assert manager.get_key() == custom_key
        assert manager.current_key_index == 4

    def test_set_custom_key_empty(self, manager):
        """Test adding empty custom key."""
        assert not manager.set_custom_key("")
        assert not manager.set_custom_key("   ")
        assert manager.key_count == 3

    def test_reset(self, manager, sample_keys):
        """Test resetting to first key."""
        manager.rotate_key()
        manager.rotate_key()
        assert manager.current_key_index == 3
        
        manager.reset()
        assert manager.current_key_index == 1
        assert manager.get_key() == sample_keys[0]


class TestRateLimitDetection:
    """Test rate limit error detection."""

    def test_is_rate_limit_error_patterns(self, manager):
        """Test various rate limit error patterns."""
        rate_limit_errors = [
            Exception("rate limit exceeded"),
            Exception("quota exceeded"),
            Exception("resource exhausted"),
            Exception("too many requests"),
            Exception("Error 429"),
            Exception("RESOURCE_EXHAUSTED"),
            Exception("ResourceExhausted"),
        ]
        
        for error in rate_limit_errors:
            assert manager.is_rate_limit_error(error)

    def test_is_not_rate_limit_error(self, manager):
        """Test non-rate-limit errors."""
        other_errors = [
            Exception("invalid api key"),
            Exception("network error"),
            ValueError("invalid input"),
        ]
        
        for error in other_errors:
            assert not manager.is_rate_limit_error(error)


class TestCallWithRetry:
    """Test call_with_retry functionality."""

    def test_call_with_retry_success(self, manager):
        """Test successful call without retry."""
        mock_func = MagicMock(return_value="success")
        result = manager.call_with_retry(mock_func)
        
        assert result == "success"
        assert mock_func.call_count == 1

    def test_call_with_retry_rate_limit_then_success(self, manager):
        """Test retry after rate limit error."""
        mock_func = MagicMock(
            side_effect=[
                Exception("rate limit exceeded"),
                "success",
            ]
        )
        
        with patch("time.sleep"):
            result = manager.call_with_retry(mock_func)
        
        assert result == "success"
        assert mock_func.call_count == 2
        assert manager.current_key_index == 2

    def test_call_with_retry_all_keys_exhausted(self, manager):
        """Test when all keys hit rate limit."""
        mock_func = MagicMock(side_effect=Exception("rate limit exceeded"))
        
        with patch("time.sleep"):
            with pytest.raises(RuntimeError, match="rotation exhausted"):
                manager.call_with_retry(mock_func)
        
        assert mock_func.call_count == 3

    def test_call_with_retry_non_rate_limit_error(self, manager):
        """Test that non-rate-limit errors are raised immediately."""
        mock_func = MagicMock(side_effect=ValueError("invalid input"))
        
        with pytest.raises(ValueError, match="invalid input"):
            manager.call_with_retry(mock_func)
        
        assert mock_func.call_count == 1

    def test_call_with_retry_rotation_disabled(self, manager):
        """Test retry with rotation disabled."""
        mock_func = MagicMock(side_effect=Exception("rate limit exceeded"))
        
        with pytest.raises(RuntimeError, match="rotation disabled"):
            manager.call_with_retry(mock_func, enable_rotation=False)
        
        assert mock_func.call_count == 1

    def test_call_with_retry_recreate_func(self, manager):
        """Test retry with function recreation."""
        call_count = 0
        
        def create_func():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return lambda: (_ for _ in ()).throw(Exception("rate limit exceeded"))
            return lambda: "success"
        
        with patch("time.sleep"):
            result = manager.call_with_retry(
                create_func(),
                recreate_func=create_func
            )
        
        assert result == "success"
        assert manager.current_key_index == 2


class TestSingleton:
    """Test singleton pattern."""

    def test_get_instance_creates_singleton(self, sample_keys):
        """Test that get_instance creates singleton."""
        manager1 = GeminiKeyManager.get_instance(keys=sample_keys)
        manager2 = GeminiKeyManager.get_instance()
        
        assert manager1 is manager2

    def test_reset_instance(self, sample_keys):
        """Test resetting singleton instance."""
        manager1 = GeminiKeyManager.get_instance(keys=sample_keys)
        GeminiKeyManager.reset_instance()
        manager2 = GeminiKeyManager.get_instance(keys=sample_keys)
        
        assert manager1 is not manager2


class TestLogging:
    """Test logging functionality."""

    def test_log_levels(self, sample_keys):
        """Test different log levels."""
        for level in [LogLevel.SILENT, LogLevel.ERROR, LogLevel.WARN, LogLevel.INFO, LogLevel.DEBUG]:
            manager = GeminiKeyManager(keys=sample_keys, log_level=level)
            assert manager._log_level == level

    def test_key_preview(self, manager):
        """Test key preview for logging."""
        key = "AIzaSyAOUYWFy8YTmqT5Mt11l_aE8zYBIjN-BV4"
        preview = manager._key_preview(key)
        assert preview.startswith("AIzaSyAOUY")
        assert preview.endswith("BV4")
        assert "..." in preview

    def test_key_preview_short_key(self, manager):
        """Test key preview for short keys."""
        short_key = "short"
        preview = manager._key_preview(short_key)
        assert preview == "short"

    def test_key_preview_none(self, manager):
        """Test key preview for None."""
        preview = manager._key_preview(None)
        assert preview == "None"
