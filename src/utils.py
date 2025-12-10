# src/utils.py - Production Ready Utilities
import pandas as pd
import numpy as np
import logging
from typing import Tuple, List, Optional, Union
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

# Configure logger
logger = logging.getLogger(__name__)

# ===========================
# Data Loading
# ===========================

def load_dataset(file_path: Union[str, object], encoding: str = 'utf-8') -> pd.DataFrame:
    """
    Load dataset from CSV file with robust error handling.
    
    Args:
        file_path: Path to CSV file or file-like object
        encoding: File encoding (default: 'utf-8')
    
    Returns:
        pandas DataFrame
    
    Raises:
        ValueError: If file cannot be loaded or is invalid
    """
    try:
        # Handle both file paths and uploaded file objects
        if hasattr(file_path, 'read'):
            df = pd.read_csv(file_path, encoding=encoding)
        else:
            df = pd.read_csv(file_path, encoding=encoding)
        
        if df.empty:
            raise ValueError("Loaded dataset is empty")
        
        logger.info(f"Dataset loaded successfully. Shape: {df.shape}")
        return df
        
    except UnicodeDecodeError:
        logger.warning(f"Failed with {encoding} encoding, trying latin-1")
        try:
            if hasattr(file_path, 'read'):
                file_path.seek(0)  # Reset file pointer
                df = pd.read_csv(file_path, encoding='latin-1')
            else:
                df = pd.read_csv(file_path, encoding='latin-1')
            
            logger.info(f"Dataset loaded with latin-1 encoding. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise ValueError(f"Could not load dataset: {e}")
    
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise ValueError(f"Error loading dataset: {e}")

# ===========================
# Data Splitting
# ===========================

def safe_split(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train, validation, and test sets with validation.
    
    Args:
        df: Input DataFrame
        target_col: Name of target column
        test_size: Proportion of test set (0-1)
        val_size: Proportion of validation set from remaining data (0-1)
        random_state: Random seed for reproducibility
        stratify: Whether to use stratified split for classification
    
    Returns:
        train_df, val_df, test_df
    
    Raises:
        ValueError: If split parameters are invalid
    """
    try:
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset")
        
        if not 0 < test_size < 1:
            raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
        
        if not 0 < val_size < 1:
            raise ValueError(f"val_size must be between 0 and 1, got {val_size}")
        
        # Check if we have enough samples
        min_samples = int(1 / min(test_size, val_size)) + 1
        if len(df) < min_samples:
            raise ValueError(f"Dataset too small for split. Need at least {min_samples} samples, got {len(df)}")
        
        # Determine if stratification is possible
        stratify_param = None
        if stratify:
            unique_values = df[target_col].nunique()
            min_class_count = df[target_col].value_counts().min()
            
            # Only stratify if we have reasonable class distribution
            if unique_values < len(df) * 0.5 and min_class_count >= 2:
                stratify_param = df[target_col]
                logger.info("Using stratified split")
            else:
                logger.info("Stratification disabled: unsuitable for target distribution")
        
        # First split: separate test set
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_param
        )
        
        # Second split: separate validation from training
        # Adjust val_size relative to remaining data
        adjusted_val_size = val_size / (1 - test_size)
        
        stratify_param_2 = None
        if stratify_param is not None:
            stratify_param_2 = train_val_df[target_col]
        
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=adjusted_val_size,
            random_state=random_state,
            stratify=stratify_param_2
        )
        
        logger.info(f"Split completed: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        
        # Validate splits
        if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
            raise ValueError("One or more splits resulted in empty dataset")
        
        return train_df, val_df, test_df
        
    except Exception as e:
        logger.error(f"Error during split: {e}")
        raise

# ===========================
# Feature Engineering
# ===========================

def drop_high_cardinality(
    df: pd.DataFrame,
    threshold: int = 50,
    exclude_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop columns with high cardinality (too many unique values).
    
    Args:
        df: Input DataFrame
        threshold: Maximum number of unique values allowed
        exclude_cols: Columns to exclude from dropping (e.g., target)
    
    Returns:
        Cleaned DataFrame, List of dropped columns
    """
    try:
        exclude_cols = exclude_cols or []
        dropped_cols = []
        
        for col in df.columns:
            if col in exclude_cols:
                continue
            
            # Only check object/categorical columns
            if df[col].dtype in ['object', 'category']:
                unique_count = df[col].nunique()
                
                if unique_count > threshold:
                    dropped_cols.append(col)
                    logger.info(f"Dropping '{col}': {unique_count} unique values > {threshold}")
        
        if dropped_cols:
            df_clean = df.drop(columns=dropped_cols)
            logger.info(f"Dropped {len(dropped_cols)} high-cardinality columns")
            return df_clean, dropped_cols
        
        return df, []
        
    except Exception as e:
        logger.error(f"Error dropping high cardinality columns: {e}")
        return df, []

def remove_outliers_iqr(
    df: pd.DataFrame,
    columns: List[str],
    multiplier: float = 1.5
) -> pd.DataFrame:
    """
    Remove outliers using IQR (Interquartile Range) method.
    
    Args:
        df: Input DataFrame
        columns: List of numeric columns to check for outliers
        multiplier: IQR multiplier (default 1.5 for standard outliers)
    
    Returns:
        DataFrame with outliers removed
    """
    try:
        df_clean = df.copy()
        initial_rows = len(df_clean)
        
        for col in columns:
            if col not in df_clean.columns:
                logger.warning(f"Column '{col}' not found, skipping")
                continue
            
            # Check if column is numeric
            if not pd.api.types.is_numeric_dtype(df_clean[col]):
                logger.warning(f"Column '{col}' is not numeric, skipping")
                continue
            
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            
            # Filter outliers
            mask = (df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)
            outliers_count = (~mask).sum()
            
            if outliers_count > 0:
                df_clean = df_clean[mask]
                logger.info(f"Removed {outliers_count} outliers from '{col}'")
        
        final_rows = len(df_clean)
        total_removed = initial_rows - final_rows
        
        if total_removed > 0:
            logger.info(f"Total rows removed: {total_removed} ({total_removed/initial_rows*100:.2f}%)")
        
        return df_clean.reset_index(drop=True)
        
    except Exception as e:
        logger.error(f"Error removing outliers: {e}")
        return df

# ===========================
# Data Quality Checks
# ===========================

def check_data_quality(df: pd.DataFrame, target_col: Optional[str] = None) -> dict:
    """
    Perform comprehensive data quality checks.
    
    Args:
        df: Input DataFrame
        target_col: Target column name (optional)
    
    Returns:
        Dictionary with quality metrics
    """
    try:
        quality_report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().sum(),
            'missing_percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100),
            'duplicate_rows': df.duplicated().sum(),
            'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(df.select_dtypes(include=['object', 'category']).columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
        }
        
        # Check for constant columns
        constant_cols = [col for col in df.columns if df[col].nunique() == 1]
        quality_report['constant_columns'] = len(constant_cols)
        
        # Check for high missing percentage columns
        high_missing = df.columns[df.isnull().sum() / len(df) > 0.5].tolist()
        quality_report['high_missing_columns'] = len(high_missing)
        
        # Target-specific checks
        if target_col and target_col in df.columns:
            quality_report['target_missing'] = df[target_col].isnull().sum()
            quality_report['target_unique'] = df[target_col].nunique()
            
            if pd.api.types.is_numeric_dtype(df[target_col]):
                quality_report['target_mean'] = df[target_col].mean()
                quality_report['target_std'] = df[target_col].std()
            else:
                quality_report['target_distribution'] = df[target_col].value_counts().to_dict()
        
        logger.info(f"Data quality check completed: {quality_report['total_rows']} rows, {quality_report['missing_percentage']:.2f}% missing")
        
        return quality_report
        
    except Exception as e:
        logger.error(f"Error checking data quality: {e}")
        return {}

def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = 'auto',
    threshold: float = 0.5
) -> pd.DataFrame:
    """
    Handle missing values in DataFrame.
    
    Args:
        df: Input DataFrame
        strategy: 'auto', 'drop', 'impute_mean', 'impute_median', 'impute_mode'
        threshold: Drop columns with missing percentage > threshold
    
    Returns:
        DataFrame with missing values handled
    """
    try:
        df_clean = df.copy()
        
        # Drop columns with too many missing values
        cols_to_drop = []
        for col in df_clean.columns:
            missing_pct = df_clean[col].isnull().sum() / len(df_clean)
            if missing_pct > threshold:
                cols_to_drop.append(col)
                logger.info(f"Dropping '{col}': {missing_pct*100:.2f}% missing")
        
        if cols_to_drop:
            df_clean = df_clean.drop(columns=cols_to_drop)
        
        # Handle remaining missing values
        if strategy == 'drop':
            df_clean = df_clean.dropna()
            logger.info(f"Dropped rows with missing values. New shape: {df_clean.shape}")
        
        elif strategy in ['impute_mean', 'impute_median', 'auto']:
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            
            for col in numeric_cols:
                if df_clean[col].isnull().sum() > 0:
                    if strategy == 'impute_mean':
                        fill_value = df_clean[col].mean()
                    else:  # median or auto
                        fill_value = df_clean[col].median()
                    
                    df_clean[col].fillna(fill_value, inplace=True)
                    logger.info(f"Imputed '{col}' with {strategy}")
        
        elif strategy == 'impute_mode':
            for col in df_clean.columns:
                if df_clean[col].isnull().sum() > 0:
                    fill_value = df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown'
                    df_clean[col].fillna(fill_value, inplace=True)
                    logger.info(f"Imputed '{col}' with mode")
        
        return df_clean
        
    except Exception as e:
        logger.error(f"Error handling missing values: {e}")
        return df

# ===========================
# EDA Report Generation
# ===========================

def generate_eda_report(df: pd.DataFrame, target_col: Optional[str] = None) -> dict:
    """
    Generate comprehensive EDA report.
    
    Args:
        df: Input DataFrame
        target_col: Target column name (optional)
    
    Returns:
        Dictionary with EDA insights
    """
    try:
        report = {
            'basic_info': {
                'shape': df.shape,
                'columns': list(df.columns),
                'dtypes': df.dtypes.value_counts().to_dict()
            },
            'missing_values': df.isnull().sum().to_dict(),
            'summary_statistics': df.describe(include='all').to_dict(),
            'quality_check': check_data_quality(df, target_col)
        }
        
        # Numeric columns analysis
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            report['numeric_analysis'] = {
                'columns': numeric_cols,
                'correlations': df[numeric_cols].corr().to_dict() if len(numeric_cols) > 1 else {}
            }
        
        # Categorical columns analysis
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if cat_cols:
            report['categorical_analysis'] = {
                'columns': cat_cols,
                'unique_counts': {col: df[col].nunique() for col in cat_cols}
            }
        
        # Target analysis
        if target_col and target_col in df.columns:
            report['target_analysis'] = {
                'name': target_col,
                'type': str(df[target_col].dtype),
                'unique_values': df[target_col].nunique(),
                'missing_count': df[target_col].isnull().sum()
            }
            
            if pd.api.types.is_numeric_dtype(df[target_col]):
                report['target_analysis']['statistics'] = {
                    'mean': float(df[target_col].mean()),
                    'median': float(df[target_col].median()),
                    'std': float(df[target_col].std()),
                    'min': float(df[target_col].min()),
                    'max': float(df[target_col].max())
                }
            else:
                report['target_analysis']['distribution'] = df[target_col].value_counts().to_dict()
        
        logger.info("EDA report generated successfully")
        return report
        
    except Exception as e:
        logger.error(f"Error generating EDA report: {e}")
        return {}

# ===========================
# Feature Selection Helpers
# ===========================

def get_correlation_with_target(
    df: pd.DataFrame,
    target_col: str,
    method: str = 'pearson',
    top_n: int = 10
) -> pd.Series:
    """
    Get correlations of features with target variable.
    
    Args:
        df: Input DataFrame
        target_col: Target column name
        method: Correlation method ('pearson', 'spearman', 'kendall')
        top_n: Number of top correlated features to return
    
    Returns:
        Series with top correlated features
    """
    try:
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if target_col not in numeric_cols:
            logger.warning(f"Target '{target_col}' is not numeric, cannot compute correlation")
            return pd.Series()
        
        correlations = df[numeric_cols].corr(method=method)[target_col].drop(target_col)
        correlations_abs = correlations.abs().sort_values(ascending=False)
        
        logger.info(f"Computed {method} correlations with target")
        return correlations_abs.head(top_n)
        
    except Exception as e:
        logger.error(f"Error computing correlations: {e}")
        return pd.Series()

# ===========================
# Data Validation
# ===========================

def validate_dataframe(
    df: pd.DataFrame,
    required_cols: Optional[List[str]] = None,
    min_rows: int = 10
) -> Tuple[bool, str]:
    """
    Validate DataFrame meets requirements.
    
    Args:
        df: DataFrame to validate
        required_cols: List of required column names
        min_rows: Minimum number of rows required
    
    Returns:
        (is_valid, error_message)
    """
    try:
        if df is None:
            return False, "DataFrame is None"
        
        if df.empty:
            return False, "DataFrame is empty"
        
        if len(df) < min_rows:
            return False, f"DataFrame has only {len(df)} rows, need at least {min_rows}"
        
        if required_cols:
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                return False, f"Missing required columns: {missing_cols}"
        
        return True, "Validation passed"
        
    except Exception as e:
        return False, f"Validation error: {e}"

# ===========================
# Export Functions
# ===========================

def export_to_csv(df: pd.DataFrame, file_path: str, **kwargs) -> bool:
    """
    Export DataFrame to CSV with error handling.
    
    Args:
        df: DataFrame to export
        file_path: Output file path
        **kwargs: Additional arguments for to_csv
    
    Returns:
        True if successful, False otherwise
    """
    try:
        df.to_csv(file_path, index=False, **kwargs)
        logger.info(f"Data exported to {file_path}")
        return True
    except Exception as e:
        logger.error(f"Error exporting to CSV: {e}")
        return False