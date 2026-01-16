"""Async tests for GeminiKeyManager."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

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


class TestAsyncCallWithModelRetry:
    """Test async call_with_model_retry functionality."""

    @pytest.mark.asyncio
    async def test_async_call_success(self, manager):
        """Test successful async call."""
        mock_model = MagicMock()
        mock_generate = AsyncMock(return_value="async success")
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                mock_genai.GenerativeModel.return_value = mock_model
                
                result = await manager.call_with_model_retry_async(
                    "gemini-2.5-flash",
                    mock_generate
                )
        
        assert result == "async success"
        mock_generate.assert_called_once_with(mock_model)

    @pytest.mark.asyncio
    async def test_async_call_rate_limit_then_success(self, manager):
        """Test async retry after rate limit."""
        mock_model = MagicMock()
        call_count = 0
        
        async def mock_generate(model):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("rate limit exceeded")
            return "async success"
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                mock_genai.GenerativeModel.return_value = mock_model
                with patch("asyncio.sleep"):
                    result = await manager.call_with_model_retry_async(
                        "gemini-2.5-flash",
                        mock_generate
                    )
        
        assert result == "async success"
        assert call_count == 2
        assert manager.current_key_index == 2

    @pytest.mark.asyncio
    async def test_async_call_all_keys_exhausted(self, manager):
        """Test async when all keys hit rate limit."""
        mock_model = MagicMock()
        
        async def mock_generate(model):
            raise Exception("rate limit exceeded")
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                mock_genai.GenerativeModel.return_value = mock_model
                with patch("asyncio.sleep"):
                    with pytest.raises(RuntimeError, match="All 3 API keys exhausted"):
                        await manager.call_with_model_retry_async(
                            "gemini-2.5-flash",
                            mock_generate
                        )

    @pytest.mark.asyncio
    async def test_async_call_non_rate_limit_error(self, manager):
        """Test async non-rate-limit errors are raised immediately."""
        mock_model = MagicMock()
        
        async def mock_generate(model):
            raise ValueError("invalid input")
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                mock_genai.GenerativeModel.return_value = mock_model
                
                with pytest.raises(ValueError, match="invalid input"):
                    await manager.call_with_model_retry_async(
                        "gemini-2.5-flash",
                        mock_generate
                    )

    @pytest.mark.asyncio
    async def test_async_call_genai_not_available(self, manager):
        """Test async call when genai is not available."""
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", False):
            with pytest.raises(RuntimeError, match="google.generativeai not available"):
                await manager.call_with_model_retry_async(
                    "gemini-2.5-flash",
                    AsyncMock()
                )

    @pytest.mark.asyncio
    async def test_async_call_sync_function(self, manager):
        """Test async call with synchronous function."""
        mock_model = MagicMock()
        
        def sync_generate(model):
            return "sync result"
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                mock_genai.GenerativeModel.return_value = mock_model
                
                result = await manager.call_with_model_retry_async(
                    "gemini-2.5-flash",
                    sync_generate
                )
        
        assert result == "sync result"
