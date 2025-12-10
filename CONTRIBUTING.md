# Contributing to SmartML Studio Pro

First off, thank you for considering contributing to SmartML Studio Pro! It's people like you that make SmartML Studio such a great tool.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
- [Development Setup](#development-setup)
- [Pull Request Process](#pull-request-process)
- [Coding Standards](#coding-standards)
- [Testing Guidelines](#testing-guidelines)
- [Documentation](#documentation)

## Code of Conduct

This project and everyone participating in it is governed by respect, kindness, and professionalism. Please be respectful to all contributors.

## How Can I Contribute?

### Reporting Bugs

Before creating bug reports, please check the existing issues to avoid duplicates. When you create a bug report, include as many details as possible:

**Bug Report Template:**
```markdown
**Describe the bug**
A clear and concise description of what the bug is.

**To Reproduce**
Steps to reproduce the behavior:
1. Go to '...'
2. Click on '....'
3. Scroll down to '....'
4. See error

**Expected behavior**
A clear and concise description of what you expected to happen.

**Screenshots**
If applicable, add screenshots to help explain your problem.

**Environment:**
 - OS: [e.g., Windows 10, macOS 14, Ubuntu 22.04]
 - Python Version: [e.g., 3.9.7]
 - SmartML Studio Version: [e.g., 2.0]
 - Browser: [e.g., Chrome 120, Firefox 115]

**Additional context**
Add any other context about the problem here.
```

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, include:

- **Clear title and description**
- **Use case**: Why is this enhancement useful?
- **Possible implementation**: How could this be implemented?
- **Alternatives considered**: What other solutions have you considered?

### Your First Code Contribution

Unsure where to begin? Look for issues tagged with:
- `good first issue` - Simple issues for newcomers
- `help wanted` - Issues that need attention

## Development Setup

### 1. Fork and Clone

```bash
# Fork the repository on GitHub, then clone your fork
git clone https://github.com/YOUR_USERNAME/smartml-studio.git
cd smartml-studio
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
# Install in development mode
pip install -e .

# Install all dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest pytest-cov black flake8 mypy
```

### 4. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b bugfix/your-bugfix-name
```

## Pull Request Process

### 1. Before Submitting

- [ ] Ensure your code follows the [coding standards](#coding-standards)
- [ ] Add tests for new features
- [ ] Update documentation if needed
- [ ] Run all tests and ensure they pass
- [ ] Format code with Black
- [ ] Check for linting errors

### 2. Commit Messages

Follow conventional commit format:

```
type(scope): subject

body (optional)

footer (optional)
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

**Examples:**
```
feat(models): add support for neural networks

fix(preprocessing): handle missing values in categorical columns

docs(readme): update installation instructions
```

### 3. Push and Create PR

```bash
# Push your changes
git push origin feature/your-feature-name
```

Then go to GitHub and create a Pull Request with:
- **Clear title**: Summarize changes in 50 chars or less
- **Description**: Explain what and why
- **Related issues**: Link to any related issues
- **Screenshots**: If UI changes, include before/after screenshots

### 4. Code Review

- Be open to feedback
- Respond to review comments
- Make requested changes
- Mark conversations as resolved when addressed

## Coding Standards

### Python Style Guide

We follow [PEP 8](https://pep8.org/) with some modifications:

```python
# Good
def calculate_score(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Calculate accuracy score.
    
    Args:
        predictions: Model predictions
        targets: True target values
    
    Returns:
        Accuracy score between 0 and 1
    """
    return accuracy_score(targets, predictions)

# Bad
def calc_score(pred,targ):
    return accuracy_score(targ,pred)
```

### Code Formatting

Use **Black** for automatic formatting:

```bash
# Format all Python files
black .

# Check formatting without making changes
black --check .
```

### Type Hints

Always use type hints:

```python
from typing import List, Tuple, Optional, Dict, Any

def process_data(
    df: pd.DataFrame,
    columns: List[str],
    threshold: Optional[float] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Process dataframe columns."""
    # Implementation
    return processed_df, metadata
```

### Docstrings

Use Google-style docstrings:

```python
def train_model(X: pd.DataFrame, y: pd.Series, model_type: str = 'random_forest') -> Pipeline:
    """
    Train a machine learning model.
    
    This function trains a model using the provided features and target,
    with automatic preprocessing and hyperparameter tuning.
    
    Args:
        X: Feature DataFrame with shape (n_samples, n_features)
        y: Target Series with shape (n_samples,)
        model_type: Type of model to train. Options: 'random_forest',
            'xgboost', 'lightgbm'. Default: 'random_forest'
    
    Returns:
        Trained pipeline containing preprocessor and model
    
    Raises:
        ValueError: If model_type is not supported
        RuntimeError: If training fails
    
    Example:
        >>> X_train = pd.DataFrame({'age': [25, 30], 'income': [50000, 60000]})
        >>> y_train = pd.Series([0, 1])
        >>> pipeline = train_model(X_train, y_train, 'xgboost')
    """
    # Implementation
```

### Error Handling

Always use proper error handling:

```python
# Good
try:
    df = pd.read_csv(file_path)
    logger.info(f"Loaded dataset with shape {df.shape}")
except FileNotFoundError:
    logger.error(f"File not found: {file_path}")
    raise
except pd.errors.EmptyDataError:
    logger.error("CSV file is empty")
    raise ValueError("Cannot load empty CSV file")
except Exception as e:
    logger.error(f"Unexpected error loading data: {e}")
    raise

# Bad
df = pd.read_csv(file_path)  # No error handling
```

### Logging

Use proper logging instead of print:

```python
import logging

logger = logging.getLogger(__name__)

# Good
logger.info("Processing started")
logger.warning("High missing value percentage detected")
logger.error(f"Failed to process column: {e}")

# Bad
print("Processing started")  # Don't use print
```

## Testing Guidelines

### Writing Tests

Create tests in `tests/` directory:

```python
# tests/test_utils.py
import pytest
import pandas as pd
from src.utils import load_dataset, safe_split

def test_load_dataset():
    """Test dataset loading."""
    df = load_dataset('data/test_sample.csv')
    assert isinstance(df, pd.DataFrame)
    assert not df.empty

def test_safe_split():
    """Test train/val/test split."""
    df = pd.DataFrame({'A': range(100), 'target': range(100)})
    train, val, test = safe_split(df, 'target', test_size=0.2, val_size=0.2)
    
    assert len(train) > len(val)
    assert len(train) > len(test)
    assert len(train) + len(val) + len(test) == 100

def test_safe_split_small_dataset():
    """Test split with small dataset."""
    df = pd.DataFrame({'A': range(5), 'target': range(5)})
    
    with pytest.raises(ValueError):
        safe_split(df, 'target', test_size=0.2, val_size=0.2)
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src tests/

# Run specific test file
pytest tests/test_utils.py

# Run specific test
pytest tests/test_utils.py::test_load_dataset
```

## Documentation

### Update README

If your changes affect:
- Installation process
- Usage instructions
- API reference
- Examples

Please update the README.md accordingly.

### Code Comments

```python
# Good comments explain WHY, not WHAT
# Calculate IQR to detect outliers (more robust than std deviation for skewed data)
Q1 = df[col].quantile(0.25)
Q3 = df[col].quantile(0.75)
IQR = Q3 - Q1

# Bad comments explain WHAT (obvious from code)
# Calculate Q1
Q1 = df[col].quantile(0.25)
```

### Changelog

Add your changes to CHANGELOG.md under "Unreleased" section:

```markdown
## [Unreleased]

### Added
- Feature X that does Y

### Fixed
- Bug in Z component

### Changed
- Updated behavior of W
```

## Project Structure

```
smartml-studio/
├── src/
│   ├── __init__.py
│   ├── utils.py          # Utility functions
│   ├── models.py         # Model definitions
│   └── preprocessing.py  # Preprocessing functions
├── tests/
│   ├── __init__.py
│   ├── test_utils.py
│   ├── test_models.py
│   └── test_preprocessing.py
├── data/                 # Sample datasets
├── models/              # Saved models
├── docs/                # Documentation
├── main.py              # Main application
├── requirements.txt     # Dependencies
├── README.md           # Main documentation
├── CONTRIBUTING.md     # This file
└── LICENSE             # MIT License
```

## Questions?

Feel free to:
- Open an issue with the `question` label
- Start a discussion in GitHub Discussions
- Contact the maintainers

## Recognition

Contributors will be recognized in:
- README.md Contributors section
- Release notes
- GitHub contributors page

Thank you for contributing to SmartML Studio Pro! 🎉

---

**Happy Coding!** 🚀