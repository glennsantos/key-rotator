# gemini-key-rotator

Automatic Gemini API key rotation when rate limits are hit.

## Installation

```bash
pip install gemini-key-rotator

# With google-generativeai support
pip install gemini-key-rotator[genai]
```

## Quick Start

Set up your API keys in `.env`:

```env
GEMINI_API_KEY_1=your-first-key
GEMINI_API_KEY_2=your-second-key
GEMINI_API_KEY_3=your-third-key
```

Use the manager:

```python
from gemini_key_rotator import GeminiKeyManager

manager = GeminiKeyManager()

# Automatic retry with key rotation on rate limits
result = manager.call_with_model_retry(
    'gemini-2.5-flash',
    lambda model: model.generate_content("Hello!").text
)
```

## Features

- Automatic key rotation on rate limit errors (429, RESOURCE_EXHAUSTED)
- Configurable logging (silent, error, warn, info, debug)
- Async support via `call_with_model_retry_async`
- Opt-in singleton pattern
- Pass keys directly or load from environment

## Configuration

```python
from gemini_key_rotator import GeminiKeyManager, LogLevel

# Silent mode
manager = GeminiKeyManager(log_level=LogLevel.SILENT)

# Pass keys directly
manager = GeminiKeyManager(keys=["key1", "key2", "key3"])

# Start from specific key
manager = GeminiKeyManager(start_key_index=3)

# Disable auto-rotation
manager = GeminiKeyManager(auto_rotate=False)

# Singleton pattern (opt-in)
manager = GeminiKeyManager.get_instance()
```

## Async Usage

```python
import asyncio
from gemini_key_rotator import GeminiKeyManager

async def main():
    manager = GeminiKeyManager()
    result = await manager.call_with_model_retry_async(
        'gemini-2.5-flash',
        lambda model: model.generate_content_async("Hello!")
    )
    print(result.text)

asyncio.run(main())
```

## License

MIT
