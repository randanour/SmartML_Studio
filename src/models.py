# src/models.py - Production Ready Models 
import numpy as np
import pandas as pd
import logging
from typing import List, Tuple, Dict, Any, Optional
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import make_scorer, r2_score, accuracy_score

# Regression Models
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
    BayesianRidge, HuberRegressor, Lars, LassoLars
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    AdaBoostRegressor, ExtraTreesRegressor, BaggingRegressor
)
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Classification Models
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier, BaggingClassifier
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import warnings
warnings.filterwarnings('ignore')

# Configure logger
logger = logging.getLogger(__name__)

# ===========================
# Model Registries
# ===========================

def get_regression_models() -> Dict[str, Any]:
    """
    Get dictionary of regression models (SVR excluded).
    
    Returns:
        Dictionary mapping model names to model instances
    """
    models = {
        # Linear Models
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(random_state=42),
        'Lasso Regression': Lasso(random_state=42),
        'ElasticNet': ElasticNet(random_state=42),
        'Bayesian Ridge': BayesianRidge(),
        'Huber Regressor': HuberRegressor(),
        'Lars': Lars(),
        'Lasso Lars': LassoLars(),
        
        # Tree-Based Models
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        
        # Boosting Models
        'Gradient Boosting': GradientBoostingRegressor(random_state=42),
        'AdaBoost': AdaBoostRegressor(random_state=42),
        'XGBoost': XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
        'LightGBM': LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1),
        
        # Ensemble Models
        'Bagging': BaggingRegressor(random_state=42, n_jobs=-1)
    }
    
    logger.info(f"Loaded {len(models)} regression models (SVR excluded)")
    return models

def get_classification_models() -> Dict[str, Any]:
    """
    Get dictionary of classification models (KNN excluded).
    
    Returns:
        Dictionary mapping model names to model instances
    """
    models = {
        # Linear Models
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1),
        'Ridge Classifier': RidgeClassifier(random_state=42),
        'SGD Classifier': SGDClassifier(random_state=42, n_jobs=-1),
        
        # Naive Bayes
        'Gaussian NB': GaussianNB(),
        
        # Discriminant Analysis
        'LDA': LinearDiscriminantAnalysis(),
        'QDA': QuadraticDiscriminantAnalysis(),
        
        # Tree-Based Models
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        
        # Boosting Models
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'AdaBoost': AdaBoostClassifier(random_state=42),
        'XGBoost': XGBClassifier(random_state=42, n_jobs=-1, verbosity=0, eval_metric='logloss'),
        'LightGBM': LGBMClassifier(random_state=42, n_jobs=-1, verbosity=-1),
        
        # Ensemble Models
        'Bagging': BaggingClassifier(random_state=42, n_jobs=-1)
    }
    
    logger.info(f"Loaded {len(models)} classification models (KNN excluded)")
    return models

# ===========================
# Hyperparameter Grids
# ===========================

def get_regression_param_grids() -> Dict[str, Dict]:
    """
    Get hyperparameter grids for regression models.
    
    Returns:
        Dictionary mapping model names to parameter grids
    """
    param_grids = {
        'Linear Regression': {},
        
        'Ridge Regression': {
            'model__alpha': [0.001, 0.01, 0.1, 1, 10, 100]
        },
        
        'Lasso Regression': {
            'model__alpha': [0.001, 0.01, 0.1, 1, 10, 100]
        },
        
        'ElasticNet': {
            'model__alpha': [0.001, 0.01, 0.1, 1, 10],
            'model__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
        },
        
        'Bayesian Ridge': {
            'model__alpha_1': [1e-7, 1e-6, 1e-5],
            'model__alpha_2': [1e-7, 1e-6, 1e-5],
            'model__lambda_1': [1e-7, 1e-6, 1e-5],
            'model__lambda_2': [1e-7, 1e-6, 1e-5]
        },
        
        'Huber Regressor': {
            'model__epsilon': [1.1, 1.35, 1.5, 2.0],
            'model__alpha': [0.0001, 0.001, 0.01, 0.1]
        },
        
        'Decision Tree': {
            'model__max_depth': [3, 5, 7, 10, 15, None],
            'model__min_samples_split': [2, 5, 10, 20],
            'model__min_samples_leaf': [1, 2, 4, 8]
        },
        
        'Random Forest': {
            'model__n_estimators': [50, 100, 200, 300],
            'model__max_depth': [5, 10, 15, 20, None],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4],
            'model__max_features': ['sqrt', 'log2', None]
        },
        
        'Extra Trees': {
            'model__n_estimators': [50, 100, 200, 300],
            'model__max_depth': [5, 10, 15, 20, None],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4]
        },
        
        'Gradient Boosting': {
            'model__n_estimators': [50, 100, 200],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 5, 7],
            'model__subsample': [0.8, 0.9, 1.0],
            'model__min_samples_split': [2, 5, 10]
        },
        
        'AdaBoost': {
            'model__n_estimators': [50, 100, 200],
            'model__learning_rate': [0.01, 0.1, 0.5, 1.0]
        },
        
        'XGBoost': {
            'model__n_estimators': [50, 100, 200],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 5, 7, 9],
            'model__subsample': [0.8, 0.9, 1.0],
            'model__colsample_bytree': [0.8, 0.9, 1.0]
        },
        
        'LightGBM': {
            'model__n_estimators': [50, 100, 200],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 5, 7, 9, -1],
            'model__num_leaves': [15, 31, 63, 127],
            'model__subsample': [0.8, 0.9, 1.0]
        },
        
        'Bagging': {
            'model__n_estimators': [10, 50, 100],
            'model__max_samples': [0.5, 0.7, 1.0],
            'model__max_features': [0.5, 0.7, 1.0]
        }
    }
    
    return param_grids

def get_classification_param_grids() -> Dict[str, Dict]:
    """
    Get hyperparameter grids for classification models.
    
    Returns:
        Dictionary mapping model names to parameter grids
    """
    param_grids = {
        'Logistic Regression': {
            'model__C': [0.001, 0.01, 0.1, 1, 10, 100],
            'model__penalty': ['l1', 'l2'],
            'model__solver': ['liblinear', 'saga']
        },
        
        'Ridge Classifier': {
            'model__alpha': [0.001, 0.01, 0.1, 1, 10, 100]
        },
        
        'SGD Classifier': {
            'model__loss': ['hinge', 'log_loss', 'modified_huber'],
            'model__penalty': ['l1', 'l2', 'elasticnet'],
            'model__alpha': [0.0001, 0.001, 0.01, 0.1]
        },
        
        'Gaussian NB': {
            'model__var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
        },
        
        'LDA': {
            'model__solver': ['svd', 'lsqr', 'eigen']
        },
        
        'QDA': {
            'model__reg_param': [0.0, 0.1, 0.2, 0.5]
        },
        
        'Decision Tree': {
            'model__max_depth': [3, 5, 7, 10, 15, None],
            'model__min_samples_split': [2, 5, 10, 20],
            'model__min_samples_leaf': [1, 2, 4, 8],
            'model__criterion': ['gini', 'entropy']
        },
        
        'Random Forest': {
            'model__n_estimators': [50, 100, 200, 300],
            'model__max_depth': [5, 10, 15, 20, None],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4],
            'model__criterion': ['gini', 'entropy'],
            'model__max_features': ['sqrt', 'log2', None]
        },
        
        'Extra Trees': {
            'model__n_estimators': [50, 100, 200, 300],
            'model__max_depth': [5, 10, 15, 20, None],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4],
            'model__criterion': ['gini', 'entropy']
        },
        
        'Gradient Boosting': {
            'model__n_estimators': [50, 100, 200],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 5, 7],
            'model__subsample': [0.8, 0.9, 1.0],
            'model__min_samples_split': [2, 5, 10]
        },
        
        'AdaBoost': {
            'model__n_estimators': [50, 100, 200],
            'model__learning_rate': [0.01, 0.1, 0.5, 1.0]
        },
        
        'XGBoost': {
            'model__n_estimators': [50, 100, 200],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 5, 7, 9],
            'model__subsample': [0.8, 0.9, 1.0],
            'model__colsample_bytree': [0.8, 0.9, 1.0],
            'model__scale_pos_weight': [1, 2, 5]
        },
        
        'LightGBM': {
            'model__n_estimators': [50, 100, 200],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 5, 7, 9, -1],
            'model__num_leaves': [15, 31, 63, 127],
            'model__subsample': [0.8, 0.9, 1.0]
        },
        
        'Bagging': {
            'model__n_estimators': [10, 50, 100],
            'model__max_samples': [0.5, 0.7, 1.0],
            'model__max_features': [0.5, 0.7, 1.0]
        }
    }
    
    return param_grids

# ===========================
# Training Functions
# ===========================

def train_models(
    preprocessor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    task: str = 'regression',
    models_to_run: Optional[List[str]] = None,
    n_jobs: int = -1
) -> List[Tuple[str, float, Pipeline]]:
    """
    Train multiple models and return leaderboard.
    
    Args:
        preprocessor: Fitted preprocessor
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        task: 'regression' or 'classification'
        models_to_run: List of model names to train (None = all)
        n_jobs: Number of parallel jobs
    
    Returns:
        List of (model_name, score, pipeline) sorted by score
    """
    try:
        logger.info(f"Starting {task} training with {len(X_train)} samples")
        
        # Get models
        if task == 'regression':
            all_models = get_regression_models()
            scoring_metric = r2_score
        else:
            all_models = get_classification_models()
            scoring_metric = accuracy_score
        
        # Filter models if specified
        if models_to_run:
            models = {k: v for k, v in all_models.items() if k in models_to_run}
        else:
            models = all_models
        
        if not models:
            raise ValueError("No models selected for training")
        
        logger.info(f"Training {len(models)} models")
        
        leaderboard = []
        
        for model_name, model in models.items():
            try:
                logger.info(f"Training {model_name}...")
                
                # Create pipeline
                pipeline = Pipeline([
                    ('preprocessor', preprocessor),
                    ('model', model)
                ])
                
                # Train
                pipeline.fit(X_train, y_train)
                
                # Predict on validation
                y_pred = pipeline.predict(X_val)
                
                # Score
                score = scoring_metric(y_val, y_pred)
                
                leaderboard.append((model_name, score, pipeline))
                logger.info(f"{model_name} - Score: {score:.4f}")
                
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                continue
        
        if not leaderboard:
            raise ValueError("No models trained successfully")
        
        # Sort by score (descending)
        leaderboard.sort(key=lambda x: x[1], reverse=True)
        
        logger.info(f"Training completed. Best model: {leaderboard[0][0]} (Score: {leaderboard[0][1]:.4f})")
        
        return leaderboard
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

# ===========================
# Hyperparameter Tuning
# ===========================

def tune_pipeline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    task: str = 'regression',
    n_iter: int = 20,
    cv: int = 5,
    n_jobs: int = -1,
    random_state: int = 42
) -> RandomizedSearchCV:
    """
    Perform hyperparameter tuning using RandomizedSearchCV.
    
    Args:
        pipeline: Pipeline to tune
        X: Training features
        y: Training target
        task: 'regression' or 'classification'
        n_iter: Number of parameter settings sampled
        cv: Number of cross-validation folds
        n_jobs: Number of parallel jobs
        random_state: Random seed
    
    Returns:
        Fitted RandomizedSearchCV object
    """
    try:
        # Get model name from pipeline
        model_name = pipeline.named_steps['model'].__class__.__name__
        
        # Map common model class names to our naming
        name_mapping = {
            'LinearRegression': 'Linear Regression',
            'Ridge': 'Ridge Regression',
            'Lasso': 'Lasso Regression',
            'RandomForestRegressor': 'Random Forest',
            'RandomForestClassifier': 'Random Forest',
            'GradientBoostingRegressor': 'Gradient Boosting',
            'GradientBoostingClassifier': 'Gradient Boosting',
            'XGBRegressor': 'XGBoost',
            'XGBClassifier': 'XGBoost',
            'LGBMRegressor': 'LightGBM',
            'LGBMClassifier': 'LightGBM',
            'DecisionTreeRegressor': 'Decision Tree',
            'DecisionTreeClassifier': 'Decision Tree',
            'LogisticRegression': 'Logistic Regression',
            'AdaBoostRegressor': 'AdaBoost',
            'AdaBoostClassifier': 'AdaBoost',
            'ExtraTreesRegressor': 'Extra Trees',
            'ExtraTreesClassifier': 'Extra Trees',
            'BaggingRegressor': 'Bagging',
            'BaggingClassifier': 'Bagging'
        }
        
        model_key = name_mapping.get(model_name, model_name)
        
        logger.info(f"Tuning {model_key} with {n_iter} iterations and {cv} CV folds")
        
        # Get parameter grid
        if task == 'regression':
            param_grids = get_regression_param_grids()
        else:
            param_grids = get_classification_param_grids()
        
        param_grid = param_grids.get(model_key, {})
        
        if not param_grid:
            logger.warning(f"No parameter grid found for {model_key}, using default parameters")
            # Return a mock object with the original pipeline as best_estimator_
            class MockSearch:
                def __init__(self, pipe):
                    self.best_estimator_ = pipe
                    self.best_params_ = {}
                    self.best_score_ = 0.0
            return MockSearch(pipeline)
        
        # Define scoring
        if task == 'regression':
            scoring = 'r2'
        else:
            scoring = 'accuracy'
        
        # Create RandomizedSearchCV
        random_search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=0,
            error_score='raise'
        )
        
        # Fit
        random_search.fit(X, y)
        
        logger.info(f"Tuning completed. Best score: {random_search.best_score_:.4f}")
        logger.info(f"Best parameters: {random_search.best_params_}")
        
        return random_search
        
    except Exception as e:
        logger.error(f"Hyperparameter tuning failed: {e}")
        raise

# ===========================
# Model Evaluation
# ===========================

def evaluate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    task: str = 'regression'
) -> Dict[str, float]:
    """
    Evaluate model and return comprehensive metrics.
    
    Args:
        pipeline: Trained pipeline
        X: Features
        y: Target
        task: 'regression' or 'classification'
    
    Returns:
        Dictionary of metrics
    """
    try:
        y_pred = pipeline.predict(X)
        
        if task == 'regression':
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            
            metrics = {
                'r2_score': r2_score(y, y_pred),
                'rmse': mean_squared_error(y, y_pred, squared=False),
                'mae': mean_absolute_error(y, y_pred),
                'mse': mean_squared_error(y, y_pred)
            }
        else:
            from sklearn.metrics import (
                accuracy_score, precision_recall_fscore_support,
                roc_auc_score
            )
            
            metrics = {
                'accuracy': accuracy_score(y, y_pred)
            }
            
            precision, recall, f1, _ = precision_recall_fscore_support(
                y, y_pred, average='weighted', zero_division=0
            )
            
            metrics.update({
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            })
            
            # Try to get ROC-AUC for binary classification
            try:
                if len(np.unique(y)) == 2 and hasattr(pipeline, 'predict_proba'):
                    y_proba = pipeline.predict_proba(X)[:, 1]
                    metrics['roc_auc'] = roc_auc_score(y, y_proba)
            except:
                pass
        
        logger.info(f"Model evaluation completed: {metrics}")
        return metrics
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        return {}

# ===========================
# Cross-Validation
# ===========================

def cross_validate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    task: str = 'regression',
    cv: int = 5,
    n_jobs: int = -1
) -> Dict[str, Any]:
    """
    Perform cross-validation on model.
    
    Args:
        pipeline: Model pipeline
        X: Features
        y: Target
        task: 'regression' or 'classification'
        cv: Number of folds
        n_jobs: Number of parallel jobs
    
    Returns:
        Dictionary with CV results
    """
    try:
        logger.info(f"Performing {cv}-fold cross-validation")
        
        if task == 'regression':
            scoring = 'r2'
        else:
            scoring = 'accuracy'
        
        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs
        )
        
        results = {
            'scores': scores.tolist(),
            'mean_score': float(scores.mean()),
            'std_score': float(scores.std()),
            'min_score': float(scores.min()),
            'max_score': float(scores.max())
        }
        
        logger.info(f"CV completed. Mean score: {results['mean_score']:.4f} (+/- {results['std_score']:.4f})")
        
        return results
        
    except Exception as e:
        logger.error(f"Cross-validation failed: {e}")
        return {}

# ===========================
# Feature Importance
# ===========================

def get_feature_importance(
    pipeline: Pipeline,
    feature_names: List[str],
    top_n: int = 10
) -> pd.DataFrame:
    """
    Extract feature importance from trained model.
    
    Args:
        pipeline: Trained pipeline
        feature_names: List of feature names
        top_n: Number of top features to return
    
    Returns:
        DataFrame with feature importance
    """
    try:
        model = pipeline.named_steps['model']
        
        # Check if model has feature_importances_
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        # Check if model has coef_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_).flatten()
        else:
            logger.warning("Model does not support feature importance extraction")
            return pd.DataFrame()
        
        # Handle transformed features (after preprocessing)
        preprocessor = pipeline.named_steps.get('preprocessor')
        if preprocessor is not None:
            try:
                # Get feature names after transformation
                feature_names_out = preprocessor.get_feature_names_out()
            except:
                # If can't get transformed names, use original
                feature_names_out = feature_names
        else:
            feature_names_out = feature_names
        
        # Ensure matching lengths
        min_len = min(len(importances), len(feature_names_out))
        importances = importances[:min_len]
        feature_names_out = feature_names_out[:min_len]
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names_out,
            'importance': importances
        })
        
        importance_df = importance_df.sort_values('importance', ascending=False).head(top_n)
        
        logger.info(f"Extracted top {top_n} feature importances")
        return importance_df
        
    except Exception as e:
        logger.error(f"Error extracting feature importance: {e}")
        return pd.DataFrame()