# 🤖 SmartML Studio Pro

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**SmartML Studio Pro** is a production-ready, enterprise-grade AutoML platform built with Streamlit. It provides an intuitive interface for automated machine learning workflows, supporting both regression and classification tasks.

## ✨ Key Features

- 🚀 **Automated Machine Learning**: Train multiple models with a single click
- 📊 **Comprehensive EDA**: Built-in exploratory data analysis tools
- 🔧 **Smart Preprocessing**: Automatic feature engineering and data cleaning
- ⚡ **Hyperparameter Tuning**: Automated optimization with RandomizedSearchCV
- 📈 **Rich Visualizations**: Interactive charts and plots
- 💾 **Model Deployment**: Save and export trained models with metadata
- 🎯 **Production Ready**: Robust error handling and logging
- 📝 **Detailed Reporting**: Comprehensive evaluation metrics

## 🎯 Supported Models

### Regression Models (16 Models)

#### Linear Models
- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet
- Bayesian Ridge
- Huber Regressor
- Lars
- Lasso Lars

#### Tree-Based Models
- Decision Tree
- Random Forest
- Extra Trees

#### Boosting Models
- Gradient Boosting
- AdaBoost
- XGBoost
- LightGBM

#### Ensemble Models
- Bagging Regressor

### Classification Models (14 Models)

#### Linear Models
- Logistic Regression
- Ridge Classifier
- SGD Classifier

#### Probabilistic Models
- Gaussian Naive Bayes

#### Discriminant Analysis
- Linear Discriminant Analysis (LDA)
- Quadratic Discriminant Analysis (QDA)

#### Tree-Based Models
- Decision Tree
- Random Forest
- Extra Trees

#### Boosting Models
- Gradient Boosting
- AdaBoost
- XGBoost
- LightGBM

#### Ensemble Models
- Bagging Classifier

> **Note**: SVR and KNN models are intentionally excluded for production optimization.

## 📁 Project Structure

```
smartml-studio/
│
├── main.py                 # Main Streamlit application
├── src/
│   ├── __init__.py
│   ├── utils.py           # Utility functions
│   └── models.py          # Model definitions and training
│
├── data/                   # Sample datasets (optional)
│   ├── regression_sample.csv
│   └── classification_sample.csv
│
├── models/                 # Saved models directory
│
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── smartml_studio.log     # Application logs

```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/smartml-studio.git
cd smartml-studio
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Create Required Directories

```bash
mkdir -p src data models
touch src/__init__.py
```

## 📦 Dependencies

```
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.0
```

## 🎮 Usage

### Running the Application

```bash
streamlit run main.py
```

The application will open in your default web browser at `http://localhost:8501`

### Workflow Guide

#### 1️⃣ **Data Upload & Split**
- Upload your CSV file or use demo datasets
- Select target column
- Configure train/validation/test split ratios
- Handle high-cardinality columns

#### 2️⃣ **Exploratory Data Analysis**
- View dataset statistics
- Check data types and missing values
- Analyze data quality

#### 3️⃣ **Preprocessing**
- Remove outliers using IQR method
- Configure scaling (Standard/Robust/None)
- Set categorical encoding (One-Hot/None)

#### 4️⃣ **Visualization**
- Generate distribution plots
- Create box plots
- Build scatter plots

#### 5️⃣ **Correlation Analysis**
- View correlation heatmaps
- Analyze feature relationships
- Identify top correlations with target

#### 6️⃣ **AutoML Training**
- Select models to train
- Configure parallel processing
- View model leaderboard
- Compare model performance

#### 7️⃣ **Tuning & Deployment**
- Select best model for tuning
- Run hyperparameter optimization
- Evaluate on test set
- Save model with metadata
- Export model information

## 📊 Example: Complete Workflow

### 1. Prepare Your Data

```python
import pandas as pd
import numpy as np

# Create sample regression dataset
np.random.seed(42)
data = pd.DataFrame({
    'age': np.random.randint(18, 80, 1000),
    'income': np.random.randint(20000, 150000, 1000),
    'experience': np.random.randint(0, 40, 1000),
    'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 1000),
    'city': np.random.choice(['New York', 'Los Angeles', 'Chicago'], 1000),
    'salary': np.random.randint(30000, 200000, 1000)  # Target
})

data.to_csv('data/regression_sample.csv', index=False)
```

### 2. Load and Train

1. Start the application: `streamlit run main.py`
2. Upload `regression_sample.csv`
3. Select `salary` as target
4. Click "Split Dataset"
5. Configure preprocessing in Tab 3
6. Select models in Tab 6
7. Click "Start Training"

### 3. Tune and Deploy

1. Review leaderboard
2. Select top model
3. Configure tuning parameters
4. Click "Start Hyperparameter Tuning"
5. Evaluate on test set
6. Save model

## 🔧 Advanced Configuration

### Custom Model Selection

```python
# In Tab 6: AutoML Training
selected_models = [
    'Random Forest',
    'XGBoost',
    'LightGBM',
    'Gradient Boosting'
]
```

### Preprocessing Options

```python
# Outlier removal: IQR method with 1.5 multiplier
# Scaling options: 'standard', 'robust', 'none'
# Encoding options: 'onehot', 'none'
```

### Hyperparameter Tuning

```python
# RandomizedSearchCV parameters
n_iter = 20  # Number of parameter settings
cv = 5       # Cross-validation folds
n_jobs = 4   # Parallel jobs
```

## 📈 Performance Metrics

### Regression Metrics
- **R² Score**: Coefficient of determination
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MSE**: Mean Squared Error

### Classification Metrics
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction accuracy
- **Recall**: True positive rate
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve (binary)

## 🛠️ API Reference

### Core Functions

#### `load_dataset(file_path, encoding='utf-8')`
Load CSV dataset with robust error handling.

**Parameters:**
- `file_path`: Path to CSV file or file-like object
- `encoding`: File encoding (default: 'utf-8')

**Returns:** pandas DataFrame

#### `safe_split(df, target_col, test_size=0.2, val_size=0.2, random_state=42)`
Split dataset into train, validation, and test sets.

**Parameters:**
- `df`: Input DataFrame
- `target_col`: Target column name
- `test_size`: Test set proportion (0-1)
- `val_size`: Validation set proportion (0-1)
- `random_state`: Random seed

**Returns:** train_df, val_df, test_df

#### `train_models(preprocessor, X_train, y_train, X_val, y_val, task='regression')`
Train multiple models and return leaderboard.

**Parameters:**
- `preprocessor`: Fitted preprocessor
- `X_train`: Training features
- `y_train`: Training target
- `X_val`: Validation features
- `y_val`: Validation target
- `task`: 'regression' or 'classification'

**Returns:** List of (model_name, score, pipeline)

#### `tune_pipeline(pipeline, X, y, task='regression', n_iter=20, cv=5)`
Perform hyperparameter tuning.

**Parameters:**
- `pipeline`: Pipeline to tune
- `X`: Training features
- `y`: Training target
- `task`: 'regression' or 'classification'
- `n_iter`: Number of iterations
- `cv`: Cross-validation folds

**Returns:** Fitted RandomizedSearchCV object

## 📝 Logging

All operations are logged to `smartml_studio.log` with the following format:

```
2024-12-11 10:30:45 - src.utils - INFO - Dataset loaded successfully. Shape: (1000, 6)
2024-12-11 10:31:12 - src.models - INFO - Training Random Forest...
2024-12-11 10:31:45 - src.models - INFO - Random Forest - Score: 0.8542
```

## 🐛 Troubleshooting

### Common Issues

**Issue**: Import errors for custom modules
```bash
# Solution: Ensure __init__.py exists in src/
touch src/__init__.py
```

**Issue**: Missing dependencies
```bash
# Solution: Reinstall requirements
pip install -r requirements.txt --upgrade
```

**Issue**: Dataset too small for split
```bash
# Solution: Ensure dataset has at least 50 samples
# Adjust test_size and val_size percentages
```

**Issue**: High cardinality warning
```bash
# Solution: Enable "Drop high-cardinality columns" option
# Or manually remove problematic columns before upload
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Setup

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Powered by [scikit-learn](https://scikit-learn.org/)
- Enhanced with [XGBoost](https://xgboost.readthedocs.io/) and [LightGBM](https://lightgbm.readthedocs.io/)

## 📧 Contact

For questions, issues, or suggestions, please open an issue on GitHub.

## 🔮 Future Enhancements

- [ ] Add support for time series analysis
- [ ] Implement deep learning models
- [ ] Add feature engineering automation
- [ ] Support for imbalanced datasets
- [ ] Model interpretability (SHAP values)
- [ ] API endpoint for model serving
- [ ] Docker containerization
- [ ] Multi-target prediction support
- [ ] Automated feature selection
- [ ] Real-time model monitoring

## 📊 Version History

### Version 2.0 (Current)
- Production-ready codebase
- Excluded SVR and KNN models
- Enhanced error handling
- Comprehensive logging
- Improved UI/UX
- Advanced preprocessing options
- Model metadata tracking

### Version 1.0
- Initial release
- Basic AutoML functionality
- Support for regression and classification

---

**Made with ❤️ for the Data Science Community**

⭐ Star this repository if you find it helpful!