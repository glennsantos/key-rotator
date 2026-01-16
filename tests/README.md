# Tests for Gemini Key Rotator

This directory contains comprehensive tests for the `gemini-key-rotator` package.

## Test Structure

- `test_manager.py` - Core functionality tests
  - Initialization with keys from environment or parameters
  - Key rotation and management
  - Rate limit detection
  - Retry logic with automatic rotation
  - Singleton pattern
  - Logging functionality

- `test_integration.py` - Integration tests
  - Google GenerativeAI integration
  - Model retry functionality
  - End-to-end scenarios

- `test_async.py` - Async functionality tests
  - Async model retry with rate limit handling
  - Async error handling

## Running Tests

Run all tests:
```bash
pytest tests/
```

Run with verbose output:
```bash
pytest tests/ -v
```

Run specific test file:
```bash
pytest tests/test_manager.py
```

Run specific test class:
```bash
pytest tests/test_manager.py::TestKeyRotation
```

Run specific test:
```bash
pytest tests/test_manager.py::TestKeyRotation::test_rotate_key
```

Run with coverage:
```bash
pytest tests/ --cov=gemini_key_rotator --cov-report=html
```

## Test Coverage

The test suite covers:
- ✅ Key loading from environment variables
- ✅ Key rotation (manual and automatic)
- ✅ Rate limit error detection
- ✅ Retry logic with multiple keys
- ✅ Singleton pattern
- ✅ Custom key management
- ✅ GenAI integration
- ✅ Async operations
- ✅ Error handling
- ✅ Logging at different levels

## Requirements

Install test dependencies:
```bash
pip install -e ".[dev]"
```

Or install individually:
```bash
pip install pytest pytest-asyncio
```
