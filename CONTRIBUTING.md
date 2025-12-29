# Contributing to XAI-PE Analyzer

Thank you for your interest in contributing!

## How to Contribute

### Reporting Bugs

1. Check existing issues first
2. Create a new issue with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - System information (OS, Python version)

### Feature Requests

1. Open an issue describing the feature
2. Explain the use case
3. Discuss before implementing

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Add tests if applicable
5. Run tests: `pytest tests/`
6. Commit with clear messages
7. Push and create a Pull Request

### Code Style

- Follow PEP 8
- Use type hints
- Add docstrings to functions/classes
- Keep functions focused and small

### Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src/xai_pe
```

## Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/xai-pe-analyzer.git
cd xai-pe-analyzer

# Create virtual environment
python -m venv venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install in development mode
pip install -e .
pip install -r requirements.txt
```

## Questions?

Open an issue or start a discussion!
