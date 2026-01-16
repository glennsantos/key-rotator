#!/bin/bash
# Test runner script for gemini-key-rotator

echo "Running tests for gemini-key-rotator..."
echo ""

# Run tests with pytest
python3 -m pytest tests/ -v --tb=short

# Check exit code
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ All tests passed!"
else
    echo ""
    echo "❌ Some tests failed"
    exit 1
fi
