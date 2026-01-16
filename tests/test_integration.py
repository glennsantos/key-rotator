"""Integration tests for GeminiKeyManager."""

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


class TestGenAIIntegration:
    """Test integration with google.generativeai."""

    def test_configure_genai_success(self, manager):
        """Test configuring genai with current key."""
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                result = manager.configure_genai()
                
                assert result is True
                mock_genai.configure.assert_called_once_with(
                    api_key=manager.get_key()
                )

    def test_configure_genai_not_available(self, manager):
        """Test configuring genai when not available."""
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", False):
            result = manager.configure_genai()
            assert result is False

    def test_configure_genai_no_keys(self):
        """Test configuring genai with no keys."""
        with patch("gemini_key_rotator.manager.load_dotenv"):
            with patch.dict("os.environ", {}, clear=True):
                manager = GeminiKeyManager()
                with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
                    result = manager.configure_genai()
                    assert result is False

    def test_rotate_key_reconfigures_genai(self, manager, sample_keys):
        """Test that rotating key reconfigures genai."""
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                manager.rotate_key()
                
                mock_genai.configure.assert_called_with(api_key=sample_keys[1])

    def test_set_key_index_reconfigures_genai(self, manager, sample_keys):
        """Test that setting key index reconfigures genai."""
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                manager.set_key_index(3)
                
                mock_genai.configure.assert_called_with(api_key=sample_keys[2])

    def test_set_custom_key_reconfigures_genai(self, manager):
        """Test that setting custom key reconfigures genai."""
        custom_key = "AIzaSyCustomKey123"
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                manager.set_custom_key(custom_key)
                
                mock_genai.configure.assert_called_with(api_key=custom_key)


class TestCallWithModelRetry:
    """Test call_with_model_retry functionality."""

    def test_call_with_model_retry_success(self, manager):
        """Test successful model call."""
        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Generated text"
        mock_model.generate_content.return_value = mock_response
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                mock_genai.GenerativeModel.return_value = mock_model
                
                result = manager.call_with_model_retry(
                    "gemini-2.5-flash",
                    lambda model: model.generate_content("test").text
                )
        
        assert result == "Generated text"
        mock_genai.configure.assert_called()
        mock_genai.GenerativeModel.assert_called_with("gemini-2.5-flash")

    def test_call_with_model_retry_rate_limit_then_success(self, manager):
        """Test model call with rate limit retry."""
        call_count = 0
        
        def create_model_response(model):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("rate limit exceeded")
            mock_response = MagicMock()
            mock_response.text = "Success after retry"
            return model.generate_content("test").text
        
        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Success after retry"
        mock_model.generate_content.return_value = mock_response
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                mock_genai.GenerativeModel.return_value = mock_model
                with patch("time.sleep"):
                    result = manager.call_with_model_retry(
                        "gemini-2.5-flash",
                        create_model_response
                    )
        
        assert result == "Success after retry"
        assert manager.current_key_index == 2

    def test_call_with_model_retry_all_keys_exhausted(self, manager):
        """Test model call when all keys hit rate limit."""
        mock_model = MagicMock()
        mock_model.generate_content.side_effect = Exception("rate limit exceeded")
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                mock_genai.GenerativeModel.return_value = mock_model
                with patch("time.sleep"):
                    with pytest.raises(RuntimeError, match="All 3 API keys exhausted"):
                        manager.call_with_model_retry(
                            "gemini-2.5-flash",
                            lambda model: model.generate_content("test")
                        )

    def test_call_with_model_retry_genai_not_available(self, manager):
        """Test model call when genai is not available."""
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", False):
            with pytest.raises(RuntimeError, match="google.generativeai not available"):
                manager.call_with_model_retry(
                    "gemini-2.5-flash",
                    lambda model: model.generate_content("test")
                )

    def test_call_with_model_retry_with_args(self, manager):
        """Test model call with additional arguments."""
        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Generated text"
        mock_model.generate_content.return_value = mock_response
        
        with patch("gemini_key_rotator.manager.GENAI_AVAILABLE", True):
            with patch("gemini_key_rotator.manager.genai") as mock_genai:
                mock_genai.GenerativeModel.return_value = mock_model
                
                result = manager.call_with_model_retry(
                    "gemini-2.5-flash",
                    lambda model: model.generate_content("test").text,
                    generation_config={"temperature": 0.7}
                )
        
        assert result == "Generated text"
        mock_genai.GenerativeModel.assert_called_with(
            "gemini-2.5-flash",
            generation_config={"temperature": 0.7}
        )


class TestEndToEndScenarios:
    """Test end-to-end scenarios."""

    def test_multiple_rotations_with_recovery(self, manager):
        """Test multiple rotations with eventual success."""
        call_count = 0
        
        def flaky_function():
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise Exception("rate limit exceeded")
            return f"success on attempt {call_count}"
        
        with patch("time.sleep"):
            result = manager.call_with_retry(flaky_function)
        
        assert result == "success on attempt 3"
        assert call_count == 3
        assert manager.current_key_index == 3

    def test_auto_rotate_disabled_workflow(self, sample_keys):
        """Test workflow with auto-rotate disabled."""
        manager = GeminiKeyManager(keys=sample_keys, auto_rotate=False)
        
        def rate_limited_func():
            raise Exception("rate limit exceeded")
        
        with pytest.raises(RuntimeError, match="rotation disabled"):
            manager.call_with_retry(rate_limited_func)
        
        # Manually rotate and try again
        manager.rotate_key()
        assert manager.current_key_index == 2

    def test_custom_key_workflow(self, manager):
        """Test adding and using custom keys."""
        initial_count = manager.key_count
        
        # Add custom key
        custom_key = "AIzaSyCustomKey123"
        manager.set_custom_key(custom_key)
        
        assert manager.key_count == initial_count + 1
        assert manager.get_key() == custom_key
        
        # Use it in a call
        mock_func = MagicMock(return_value="success with custom key")
        result = manager.call_with_retry(mock_func)
        
        assert result == "success with custom key"
