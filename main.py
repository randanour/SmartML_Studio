# main.py - SmartML Studio (Production Ready)
import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import logging
from datetime import datetime
from typing import Tuple, List, Optional, Dict, Any
import warnings

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('smartml_studio.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

# Import custom modules
try:
    from src.utils import (
        load_dataset, safe_split, drop_high_cardinality,
        remove_outliers_iqr, generate_eda_report
    )
    from src.models import (
        train_models, tune_pipeline,
        get_regression_models, get_classification_models
    )
except ImportError as e:
    logger.error(f"Failed to import custom modules: {e}")
    st.error("Missing required modules. Please ensure src/ directory contains utils.py and models.py")

# Page configuration
st.set_page_config(
    page_title="SmartML Studio Pro",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Constants
MAX_CARDINALITY = 50
MODELS_DIR = 'models'
DATA_DIR = 'data'
RANDOM_STATE = 42

# Excluded models (SVR and KNN)
EXCLUDED_MODELS = ['SVR', 'KNN', 'K-Nearest Neighbors']

# ===========================
# Helper Functions
# ===========================

def validate_dataframe(df: pd.DataFrame, name: str = "DataFrame") -> bool:
    """Validate dataframe integrity"""
    try:
        if df is None or df.empty:
            logger.warning(f"{name} is empty or None")
            return False
        if df.shape[0] < 10:
            logger.warning(f"{name} has too few rows: {df.shape[0]}")
            return False
        return True
    except Exception as e:
        logger.error(f"Error validating {name}: {e}")
        return False

def build_preprocessor_from_train(
    train_df: pd.DataFrame,
    target_col: str,
    scaling: str = 'standard',
    encoding: str = 'onehot'
) -> Tuple[ColumnTransformer, List[str], List[str], List[str]]:
    """
    Build production-ready preprocessor from training data only.
    
    Returns:
        preprocessor, feature_cols, numeric_cols, categorical_cols
    """
    try:
        if target_col not in train_df.columns:
            raise ValueError(f"Target column '{target_col}' not found in training data")

        X_train = train_df.drop(columns=[target_col])
        
        # Identify column types
        numeric_cols = X_train.select_dtypes(
            include=['int64', 'float64', 'int32', 'float32']
        ).columns.tolist()
        
        cat_cols = X_train.select_dtypes(
            include=['object', 'category', 'bool']
        ).columns.tolist()

        logger.info(f"Numeric columns: {len(numeric_cols)}, Categorical columns: {len(cat_cols)}")

        # Build numeric pipeline
        num_steps = [('imputer', SimpleImputer(strategy='median'))]
        if scaling == 'standard':
            num_steps.append(('scaler', StandardScaler()))
        elif scaling == 'robust':
            num_steps.append(('scaler', RobustScaler()))
        
        num_pipeline = Pipeline(num_steps)

        # Build categorical pipeline
        cat_pipeline = None
        if encoding == 'onehot' and len(cat_cols) > 0:
            cat_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])
        elif len(cat_cols) > 0:
            cat_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent'))
            ])

        # Create ColumnTransformer
        transformers = []
        if numeric_cols:
            transformers.append(('num', num_pipeline, numeric_cols))
        if cat_cols and cat_pipeline:
            transformers.append(('cat', cat_pipeline, cat_cols))

        if not transformers:
            raise ValueError("No valid columns found for preprocessing")

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop',
            n_jobs=-1
        )
        
        feature_cols = numeric_cols + cat_cols
        
        logger.info(f"Preprocessor built successfully with {len(feature_cols)} features")
        return preprocessor, feature_cols, numeric_cols, cat_cols
        
    except Exception as e:
        logger.error(f"Error building preprocessor: {e}")
        raise

def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate comprehensive regression metrics"""
    try:
        metrics = {
            'R²': r2_score(y_true, y_pred),
            'RMSE': mean_squared_error(y_true, y_pred, squared=False),
            'MAE': mean_absolute_error(y_true, y_pred),
            'MSE': mean_squared_error(y_true, y_pred)
        }
        return metrics
    except Exception as e:
        logger.error(f"Error calculating regression metrics: {e}")
        return {}

def calculate_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Calculate comprehensive classification metrics"""
    try:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        
        metrics = {
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        }
        
        # Add ROC-AUC for binary classification
        if y_proba is not None and len(np.unique(y_true)) == 2:
            try:
                metrics['ROC-AUC'] = roc_auc_score(y_true, y_proba[:, 1])
            except:
                pass
                
        return metrics
    except Exception as e:
        logger.error(f"Error calculating classification metrics: {e}")
        return {}

def save_model_metadata(model_path: str, metadata: Dict[str, Any]):
    """Save model metadata for tracking"""
    try:
        meta_path = model_path.replace('.joblib', '_metadata.joblib')
        joblib.dump(metadata, meta_path)
        logger.info(f"Metadata saved to {meta_path}")
    except Exception as e:
        logger.error(f"Error saving metadata: {e}")

# ===========================
# Session State Initialization
# ===========================

def initialize_session_state():
    """Initialize all session state variables"""
    defaults = {
        'df_raw': None,
        'train_df': None,
        'val_df': None,
        'test_df': None,
        'target': None,
        'task': None,
        'preprocessor': None,
        'feature_cols': None,
        'numeric_cols': None,
        'cat_cols': None,
        'leaderboard': None,
        'best_model': None,
        'training_history': [],
        'model_metadata': {}
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

initialize_session_state()

# ===========================
# Sidebar Configuration
# ===========================

with st.sidebar:
    st.title("⚙️ Configuration")
    st.markdown("---")
    
    st.subheader("📊 Dataset Info")
    if st.session_state['df_raw'] is not None:
        st.metric("Total Rows", st.session_state['df_raw'].shape[0])
        st.metric("Total Columns", st.session_state['df_raw'].shape[1])
        if st.session_state['target']:
            st.metric("Target", st.session_state['target'])
            st.metric("Task", st.session_state['task'])
    
    st.markdown("---")
    st.subheader("ℹ️ About")
    st.info("""
    **SmartML Studio Pro**
    
    Production-ready AutoML platform for:
    - Regression tasks
    - Classification tasks
    
    Excluded models: SVR, KNN
    
    Version: 2.0
    """)

# ===========================
# Main Application Header
# ===========================

st.title("🤖 SmartML Studio Pro")
st.markdown("### Enterprise-Grade AutoML Platform")
st.markdown("---")

# ===========================
# Tab Layout
# ===========================

tabs = st.tabs([
    "📤 1. Data Upload",
    "📊 2. EDA",
    "🔧 3. Preprocessing",
    "📈 4. Visualization",
    "🔗 5. Correlation",
    "🚀 6. AutoML Training",
    "⚡ 7. Tuning & Deployment"
])

# ===========================
# Tab 1: Data Upload & Split
# ===========================

with tabs[0]:
    st.header("📤 Data Upload & Split")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded = st.file_uploader(
            "Upload your CSV file",
            type=['csv'],
            help="Upload a CSV file for analysis"
        )
        
    with col2:
        demo_choice = st.selectbox(
            "Or use demo dataset:",
            ["None", "Regression Demo", "Classification Demo"]
        )
    
    # Split configuration
    st.subheader("Split Configuration")
    col1, col2 = st.columns(2)
    with col1:
        test_size_pct = st.slider("Test Set Size (%)", 5, 30, 20, 5)
    with col2:
        val_size_pct = st.slider("Validation Set Size (%)", 10, 30, 20, 5)
    
    random_state = st.number_input("Random Seed", value=RANDOM_STATE, step=1)

    df = None
    
    # Load data
    try:
        if uploaded is not None:
            df = load_dataset(uploaded)
            st.success(f"✅ File uploaded successfully: {uploaded.name}")
            logger.info(f"Uploaded file loaded: {uploaded.name}")
        else:
            if demo_choice == "Regression Demo":
                demo_path = os.path.join(DATA_DIR, 'regression_sample.csv')
                if os.path.exists(demo_path):
                    df = pd.read_csv(demo_path)
                    st.success("✅ Loaded regression demo dataset")
                    logger.info("Regression demo loaded")
                else:
                    st.warning(f"⚠️ Demo file not found: {demo_path}")
            elif demo_choice == "Classification Demo":
                demo_path = os.path.join(DATA_DIR, 'classification_sample.csv')
                if os.path.exists(demo_path):
                    df = pd.read_csv(demo_path)
                    st.success("✅ Loaded classification demo dataset")
                    logger.info("Classification demo loaded")
                else:
                    st.warning(f"⚠️ Demo file not found: {demo_path}")
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        logger.error(f"Data loading error: {e}")

    if df is not None and validate_dataframe(df, "Uploaded dataset"):
        # Display dataset info
        st.subheader("Dataset Overview")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", df.shape[0])
        with col2:
            st.metric("Columns", df.shape[1])
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
        
        # Data preview
        with st.expander("🔍 Preview Data (First 10 rows)", expanded=True):
            st.dataframe(df.head(10), use_container_width=True)
        
        # Column info
        with st.expander("📋 Column Information"):
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.astype(str),
                'Non-Null': df.count(),
                'Null %': (df.isnull().sum() / len(df) * 100).round(2)
            })
            st.dataframe(col_info, use_container_width=True)

        # High cardinality handling
        if st.checkbox("🗑️ Drop high-cardinality columns (recommended)", value=True):
            df_clean, dropped = drop_high_cardinality(df, threshold=MAX_CARDINALITY)
            if dropped:
                st.warning(f"Dropped columns: {', '.join(dropped)}")
                logger.info(f"Dropped high-cardinality columns: {dropped}")
                df = df_clean
                st.metric("New Shape", f"{df.shape[0]} × {df.shape[1]}")

        # Target selection
        st.subheader("🎯 Target Selection")
        target_col = st.selectbox(
            "Select target column",
            ['--Select Target--'] + list(df.columns),
            help="Choose the column you want to predict"
        )
        
        if target_col != '--Select Target--':
            # Task detection
            is_numeric = pd.api.types.is_numeric_dtype(df[target_col])
            unique_count = df[target_col].nunique()
            
            detected_task = 'regression' if (is_numeric and unique_count > 10) else 'classification'
            
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"Detected Task: **{detected_task.upper()}**")
            with col2:
                task = st.selectbox(
                    "Confirm or override task:",
                    [detected_task, 'regression', 'classification']
                )
            
            # Target distribution
            with st.expander("📊 Target Distribution"):
                fig, ax = plt.subplots(figsize=(10, 4))
                if task == 'regression':
                    sns.histplot(df[target_col].dropna(), kde=True, ax=ax)
                    ax.set_title(f"Distribution of {target_col}")
                else:
                    df[target_col].value_counts().plot(kind='bar', ax=ax)
                    ax.set_title(f"Class Distribution of {target_col}")
                    ax.set_xlabel("Classes")
                    ax.set_ylabel("Count")
                st.pyplot(fig)
                plt.close()
            
            # Store in session state
            st.session_state['df_raw'] = df.copy()
            st.session_state['target'] = target_col
            st.session_state['task'] = task
            
            # Split button
            if st.button("✂️ Split Dataset", type="primary", use_container_width=True):
                try:
                    train_df, val_df, test_df = safe_split(
                        df,
                        target_col,
                        test_size=test_size_pct / 100.0,
                        val_size=val_size_pct / 100.0,
                        random_state=random_state
                    )
                    
                    # Validate splits
                    if all([validate_dataframe(train_df, "Train"),
                           validate_dataframe(val_df, "Validation"),
                           validate_dataframe(test_df, "Test")]):
                        
                        st.session_state['train_df'] = train_df.reset_index(drop=True)
                        st.session_state['val_df'] = val_df.reset_index(drop=True)
                        st.session_state['test_df'] = test_df.reset_index(drop=True)
                        
                        st.success("✅ Dataset split successfully!")
                        logger.info(f"Dataset split: Train={train_df.shape[0]}, Val={val_df.shape[0]}, Test={test_df.shape[0]}")
                        
                        # Display split info
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("🎓 Train Set", train_df.shape[0])
                        with col2:
                            st.metric("✅ Validation Set", val_df.shape[0])
                        with col3:
                            st.metric("🧪 Test Set", test_df.shape[0])
                    else:
                        st.error("❌ Split validation failed. Please check your data.")
                        
                except Exception as e:
                    st.error(f"❌ Error during split: {e}")
                    logger.error(f"Split error: {e}")
    else:
        st.info("👆 Please upload a CSV file or select a demo dataset to begin.")

# ===========================
# Tab 2: EDA
# ===========================

with tabs[1]:
    st.header("📊 Exploratory Data Analysis")
    
    if st.session_state['train_df'] is None:
        st.warning("⚠️ Please complete data upload and split in Tab 1.")
    else:
        train_df = st.session_state['train_df']
        
        st.subheader("Dataset Summary")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Training Samples", train_df.shape[0])
        with col2:
            st.metric("Features", train_df.shape[1] - 1)
        with col3:
            st.metric("Target", st.session_state['target'])
        
        # Data types
        with st.expander("📋 Column Types", expanded=True):
            type_counts = train_df.dtypes.value_counts()
            st.write(type_counts)
        
        # Descriptive statistics
        with st.expander("📈 Descriptive Statistics", expanded=True):
            st.dataframe(
                train_df.describe(include='all').T,
                use_container_width=True
            )
        
        # Missing values
        with st.expander("❓ Missing Values Analysis"):
            missing = train_df.isnull().sum()
            missing = missing[missing > 0].sort_values(ascending=False)
            
            if len(missing) > 0:
                st.warning(f"Found {len(missing)} columns with missing values")
                
                fig, ax = plt.subplots(figsize=(10, 6))
                missing.plot(kind='barh', ax=ax)
                ax.set_xlabel("Missing Count")
                ax.set_title("Missing Values by Column")
                st.pyplot(fig)
                plt.close()
                
                st.dataframe(
                    pd.DataFrame({
                        'Column': missing.index,
                        'Missing Count': missing.values,
                        'Missing %': (missing.values / len(train_df) * 100).round(2)
                    }),
                    use_container_width=True
                )
            else:
                st.success("✅ No missing values found!")

# ===========================
# Tab 3: Preprocessing
# ===========================

with tabs[2]:
    st.header("🔧 Data Preprocessing")
    
    if st.session_state['train_df'] is None:
        st.warning("⚠️ Complete Tab 1 first.")
    else:
        st.info(f"**Target:** {st.session_state['target']} | **Task:** {st.session_state['task']}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            remove_outliers = st.checkbox(
                "🎯 Remove outliers (IQR method)",
                value=False,
                help="Remove outliers from numeric columns using IQR method"
            )
            scaling = st.selectbox(
                "📊 Scaling Method",
                ['standard', 'robust', 'none'],
                help="Standard: zero mean, unit variance | Robust: resistant to outliers"
            )
        
        with col2:
            encoding = st.selectbox(
                "🔢 Categorical Encoding",
                ['onehot', 'none'],
                help="One-hot encoding creates binary columns for each category"
            )
        
        if st.button("⚙️ Configure Preprocessor", type="primary", use_container_width=True):
            try:
                with st.spinner("Building preprocessor..."):
                    train_local = st.session_state['train_df'].copy()
                    
                    # Outlier removal
                    if remove_outliers:
                        numeric_cols = train_local.select_dtypes(
                            include=['int64', 'float64']
                        ).columns.tolist()
                        
                        if st.session_state['target'] in numeric_cols:
                            numeric_cols.remove(st.session_state['target'])
                        
                        train_local = remove_outliers_iqr(train_local, numeric_cols)
                        st.info(f"✅ Outliers removed. New shape: {train_local.shape}")
                        logger.info(f"Outliers removed. New shape: {train_local.shape}")
                    
                    # Build preprocessor
                    preprocessor, feature_cols, num_cols, cat_cols = build_preprocessor_from_train(
                        train_local,
                        st.session_state['target'],
                        scaling=scaling,
                        encoding=encoding
                    )
                    
                    # Update session state
                    st.session_state['preprocessor'] = preprocessor
                    st.session_state['feature_cols'] = feature_cols
                    st.session_state['numeric_cols'] = num_cols
                    st.session_state['cat_cols'] = cat_cols
                    st.session_state['train_df'] = train_local.reset_index(drop=True)
                    
                    st.success("✅ Preprocessor configured successfully!")
                    logger.info("Preprocessor configured successfully")
                    
                    # Display configuration
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Features", len(feature_cols))
                    with col2:
                        st.metric("Numeric", len(num_cols))
                    with col3:
                        st.metric("Categorical", len(cat_cols))
                    
                    with st.expander("📋 Feature List"):
                        st.write("**Numeric Features:**", num_cols if num_cols else "None")
                        st.write("**Categorical Features:**", cat_cols if cat_cols else "None")
                        
            except Exception as e:
                st.error(f"❌ Error configuring preprocessor: {e}")
                logger.error(f"Preprocessor configuration error: {e}")

# ===========================
# Tab 4: Visualization
# ===========================

with tabs[3]:
    st.header("📈 Data Visualization")
    
    if st.session_state['train_df'] is None:
        st.warning("⚠️ Complete previous tabs first.")
    else:
        df_vis = st.session_state['train_df']
        
        viz_type = st.selectbox(
            "Select Visualization Type",
            ["Distribution Plot", "Box Plot", "Scatter Plot"]
        )
        
        if viz_type in ["Distribution Plot", "Box Plot"]:
            numeric_cols = df_vis.select_dtypes(include=['int64', 'float64']).columns.tolist()
            
            if numeric_cols:
                selected_col = st.selectbox("Select Column", numeric_cols)
                
                if st.button("Generate Plot", use_container_width=True):
                    fig, ax = plt.subplots(figsize=(10, 6))
                    
                    if viz_type == "Distribution Plot":
                        sns.histplot(df_vis[selected_col].dropna(), kde=True, ax=ax)
                        ax.set_title(f"Distribution: {selected_col}")
                    else:  # Box Plot
                        sns.boxplot(y=df_vis[selected_col].dropna(), ax=ax)
                        ax.set_title(f"Box Plot: {selected_col}")
                    
                    st.pyplot(fig)
                    plt.close()
            else:
                st.info("No numeric columns available for visualization.")
        
        else:  # Scatter Plot
            numeric_cols = df_vis.select_dtypes(include=['int64', 'float64']).columns.tolist()
            
            if len(numeric_cols) >= 2:
                col1, col2 = st.columns(2)
                with col1:
                    x_col = st.selectbox("X-axis", numeric_cols)
                with col2:
                    y_cols_options = [c for c in numeric_cols if c != x_col]
                    y_col = st.selectbox("Y-axis", y_cols_options)
                
                if st.button("Generate Scatter Plot", use_container_width=True):
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.scatter(df_vis[x_col], df_vis[y_col], alpha=0.5)
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(y_col)
                    ax.set_title(f"{y_col} vs {x_col}")
                    st.pyplot(fig)
                    plt.close()
            else:
                st.info("Need at least 2 numeric columns for scatter plot.")

# ===========================
# Tab 5: Correlation Analysis
# ===========================

with tabs[4]:
    st.header("🔗 Correlation Analysis")
    
    if st.session_state['train_df'] is None:
        st.warning("⚠️ Complete previous tabs first.")
    else:
        df_corr = st.session_state['train_df']
        numeric_cols = df_corr.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        if len(numeric_cols) > 1:
            # Correlation method selection
            corr_method = st.selectbox(
                "Correlation Method",
                ["pearson", "spearman", "kendall"],
                help="Pearson: linear relationships | Spearman: monotonic relationships"
            )
            
            if st.button("🔍 Generate Correlation Heatmap", type="primary", use_container_width=True):
                try:
                    with st.spinner("Calculating correlations..."):
                        corr_matrix = df_corr[numeric_cols].corr(method=corr_method)
                        
                        fig, ax = plt.subplots(figsize=(12, 10))
                        sns.heatmap(
                            corr_matrix,
                            annot=True,
                            fmt='.2f',
                            cmap='coolwarm',
                            center=0,
                            square=True,
                            linewidths=1,
                            cbar_kws={"shrink": 0.8},
                            ax=ax
                        )
                        ax.set_title(f"Correlation Matrix ({corr_method.capitalize()})", fontsize=16, pad=20)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                        
                        # Show strongest correlations with target
                        if st.session_state['target'] in corr_matrix.columns:
                            target_corr = corr_matrix[st.session_state['target']].drop(st.session_state['target']).abs().sort_values(ascending=False)
                            
                            st.subheader("🎯 Top Correlations with Target")
                            st.dataframe(
                                pd.DataFrame({
                                    'Feature': target_corr.head(10).index,
                                    'Correlation': target_corr.head(10).values
                                }),
                                use_container_width=True
                            )
                except Exception as e:
                    st.error(f"❌ Error generating correlation matrix: {e}")
                    logger.error(f"Correlation error: {e}")
        else:
            st.info("Need at least 2 numeric columns for correlation analysis.")

# ===========================
# Tab 6: AutoML Training
# ===========================

with tabs[5]:
    st.header("🚀 AutoML Training")
    
    if st.session_state['preprocessor'] is None:
        st.warning("⚠️ Configure preprocessor in Tab 3 first.")
    else:
        st.info(f"**Task:** {st.session_state['task']} | **Features:** {len(st.session_state.get('feature_cols', []))}")
        
        # Model selection
        task = st.session_state['task']
        
        if task == 'regression':
            all_models_dict = get_regression_models()
        else:
            all_models_dict = get_classification_models()
        
        # Filter out excluded models
        all_models = [m for m in all_models_dict.keys() if m not in EXCLUDED_MODELS]
        
        st.subheader("🎯 Model Selection")
        selected_models = st.multiselect(
            "Select models to train (SVR and KNN excluded)",
            options=all_models,
            default=all_models[:3],
            help="Select one or more models for training"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            n_jobs = st.slider(
                "Parallel Jobs",
                min_value=1,
                max_value=8,
                value=4,
                help="Number of CPU cores to use"
            )
        with col2:
            cv_folds = st.slider(
                "Cross-Validation Folds",
                min_value=3,
                max_value=10,
                value=5
            )
        
        if st.button("🚀 Start Training", type="primary", use_container_width=True):
            if not selected_models:
                st.error("❌ Please select at least one model.")
            else:
                try:
                    feature_cols = st.session_state.get('feature_cols', None)
                    
                    if feature_cols is None:
                        st.error("❌ Feature columns not configured.")
                    else:
                        train_df = st.session_state['train_df']
                        val_df = st.session_state['val_df']
                        target = st.session_state['target']
                        
                        # Validate columns
                        missing_train = [c for c in feature_cols if c not in train_df.columns]
                        missing_val = [c for c in feature_cols if c not in val_df.columns]
                        
                        if missing_train or missing_val:
                            st.error(f"❌ Missing columns: Train={missing_train}, Val={missing_val}")
                        else:
                            # Prepare data
                            X_train = train_df[feature_cols].copy()
                            y_train = train_df[target].copy()
                            X_val = val_df[feature_cols].copy()
                            y_val = val_df[target].copy()
                            
                            # Training progress
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            with st.spinner("🔄 Training models..."):
                                start_time = datetime.now()
                                
                                try:
                                    leaderboard = train_models(
                                        st.session_state['preprocessor'],
                                        X_train,
                                        y_train,
                                        X_val,
                                        y_val,
                                        task=task,
                                        models_to_run=selected_models,
                                        n_jobs=n_jobs
                                    )
                                    
                                    end_time = datetime.now()
                                    duration = (end_time - start_time).total_seconds()
                                    
                                    progress_bar.progress(100)
                                    status_text.success(f"✅ Training completed in {duration:.2f} seconds!")
                                    
                                    st.session_state['leaderboard'] = leaderboard
                                    
                                    # Log training
                                    training_log = {
                                        'timestamp': datetime.now().isoformat(),
                                        'task': task,
                                        'models': selected_models,
                                        'duration': duration,
                                        'n_models': len(leaderboard)
                                    }
                                    st.session_state['training_history'].append(training_log)
                                    logger.info(f"Training completed: {training_log}")
                                    
                                    # Display results
                                    st.success(f"🎉 Training completed! Trained {len(leaderboard)} models.")
                                    
                                    # Leaderboard table
                                    st.subheader("📊 Model Leaderboard")
                                    
                                    rows = []
                                    for i, (name, score, pipe) in enumerate(leaderboard):
                                        rows.append({
                                            "🏆 Rank": i + 1,
                                            "Model": name,
                                            "Score": f"{score:.4f}",
                                            "Status": "✅ Trained"
                                        })
                                    
                                    results_df = pd.DataFrame(rows)
                                    st.dataframe(
                                        results_df,
                                        use_container_width=True,
                                        hide_index=True
                                    )
                                    
                                    # Best model highlight
                                    best_name, best_score, _ = leaderboard[0]
                                    st.success(f"🥇 **Best Model:** {best_name} (Score: {best_score:.4f})")
                                    
                                    # Score comparison chart
                                    fig, ax = plt.subplots(figsize=(10, 6))
                                    models = [name for name, _, _ in leaderboard]
                                    scores = [score for _, score, _ in leaderboard]
                                    
                                    bars = ax.barh(models, scores, color='steelblue')
                                    bars[0].set_color('gold')
                                    ax.set_xlabel('Score')
                                    ax.set_title('Model Performance Comparison')
                                    ax.grid(axis='x', alpha=0.3)
                                    plt.tight_layout()
                                    st.pyplot(fig)
                                    plt.close()
                                    
                                except Exception as e:
                                    progress_bar.empty()
                                    status_text.error(f"❌ Training failed: {e}")
                                    logger.error(f"Training error: {e}")
                                    raise
                                
                except Exception as e:
                    st.error(f"❌ Training error: {e}")
                    logger.error(f"Training failed: {e}")

# ===========================
# Tab 7: Tuning & Deployment
# ===========================

with tabs[6]:
    st.header("⚡ Hyperparameter Tuning & Deployment")
    
    if st.session_state['leaderboard'] is None:
        st.warning("⚠️ Train models in Tab 6 first.")
    else:
        leaderboard = st.session_state['leaderboard']
        
        # Display leaderboard
        st.subheader("📊 Current Leaderboard")
        for i, (name, score, _) in enumerate(leaderboard[:5]):
            col1, col2, col3 = st.columns([1, 3, 2])
            with col1:
                st.write(f"**{i+1}.**")
            with col2:
                st.write(f"**{name}**")
            with col3:
                st.metric("Score", f"{score:.4f}")
        
        st.markdown("---")
        
        # Model selection for tuning
        st.subheader("🎯 Select Model for Tuning")
        
        model_names = [name for name, _, _ in leaderboard]
        selected_model_name = st.selectbox(
            "Choose model",
            model_names,
            help="Select a model to tune its hyperparameters"
        )
        
        selected_idx = model_names.index(selected_model_name)
        selected_name, selected_score, selected_pipe = leaderboard[selected_idx]
        
        st.info(f"**Selected:** {selected_name} | **Current Score:** {selected_score:.4f}")
        
        # Tuning configuration
        col1, col2 = st.columns(2)
        with col1:
            n_iter = st.slider(
                "RandomizedSearchCV Iterations",
                min_value=10,
                max_value=100,
                value=20,
                step=10,
                help="More iterations = better results but longer training"
            )
        with col2:
            n_jobs_tune = st.slider(
                "Parallel Jobs (Tuning)",
                min_value=1,
                max_value=8,
                value=4
            )
        
        cv_folds_tune = st.slider("CV Folds for Tuning", 3, 10, 5)
        
        # Start tuning
        if st.button("⚡ Start Hyperparameter Tuning", type="primary", use_container_width=True):
            try:
                feature_cols = st.session_state.get('feature_cols', None)
                
                if feature_cols is None:
                    st.error("❌ Feature columns not configured.")
                else:
                    train_df = st.session_state['train_df']
                    target = st.session_state['target']
                    
                    X_tune = train_df[feature_cols].copy()
                    y_tune = train_df[target].copy()
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    with st.spinner(f"🔧 Tuning {selected_name}..."):
                        start_time = datetime.now()
                        
                        try:
                            rnd = tune_pipeline(
                                selected_pipe,
                                X_tune,
                                y_tune,
                                task=st.session_state['task'],
                                n_iter=n_iter,
                                cv=cv_folds_tune,
                                n_jobs=n_jobs_tune
                            )
                            
                            end_time = datetime.now()
                            duration = (end_time - start_time).total_seconds()
                            
                            progress_bar.progress(100)
                            
                            st.session_state['best_model'] = rnd.best_estimator_
                            
                            # Store metadata
                            metadata = {
                                'model_name': selected_name,
                                'task': st.session_state['task'],
                                'original_score': selected_score,
                                'tuned_score': rnd.best_score_,
                                'best_params': rnd.best_params_,
                                'cv_folds': cv_folds_tune,
                                'n_iter': n_iter,
                                'tuning_duration': duration,
                                'timestamp': datetime.now().isoformat(),
                                'feature_cols': feature_cols
                            }
                            st.session_state['model_metadata'] = metadata
                            
                            status_text.success(f"✅ Tuning completed in {duration:.2f} seconds!")
                            logger.info(f"Tuning completed: {metadata}")
                            
                            # Display results
                            st.success("🎉 Hyperparameter tuning completed!")
                            
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Original Score", f"{selected_score:.4f}")
                            with col2:
                                improvement = ((rnd.best_score_ - selected_score) / selected_score * 100)
                                st.metric(
                                    "Tuned Score",
                                    f"{rnd.best_score_:.4f}",
                                    delta=f"{improvement:+.2f}%"
                                )
                            with col3:
                                st.metric("Time", f"{duration:.1f}s")
                            
                            # Best parameters
                            with st.expander("🔍 Best Hyperparameters", expanded=True):
                                st.json(rnd.best_params_)
                            
                        except Exception as e:
                            progress_bar.empty()
                            status_text.error(f"❌ Tuning failed: {e}")
                            logger.error(f"Tuning error: {e}")
                            raise
                            
            except Exception as e:
                st.error(f"❌ Error during tuning: {e}")
                logger.error(f"Tuning failed: {e}")
        
        st.markdown("---")
        
        # Model evaluation on test set
        if st.session_state.get('best_model', None) is not None:
            st.subheader("🧪 Test Set Evaluation")
            
            if st.button("📊 Evaluate on Test Set", use_container_width=True):
                try:
                    model = st.session_state['best_model']
                    test_df = st.session_state['test_df']
                    target = st.session_state['target']
                    feature_cols = st.session_state['feature_cols']
                    
                    missing_test = [c for c in feature_cols if c not in test_df.columns]
                    
                    if missing_test:
                        st.error(f"❌ Missing columns in test set: {missing_test}")
                    else:
                        X_test = test_df[feature_cols].copy()
                        y_test = test_df[target].copy()
                        
                        with st.spinner("Evaluating on test set..."):
                            y_pred = model.predict(X_test)
                            
                            if st.session_state['task'] == 'regression':
                                # Regression metrics
                                metrics = calculate_regression_metrics(y_test, y_pred)
                                
                                st.success("✅ Test evaluation completed!")
                                
                                col1, col2, col3, col4 = st.columns(4)
                                with col1:
                                    st.metric("R² Score", f"{metrics['R²']:.4f}")
                                with col2:
                                    st.metric("RMSE", f"{metrics['RMSE']:.4f}")
                                with col3:
                                    st.metric("MAE", f"{metrics['MAE']:.4f}")
                                with col4:
                                    st.metric("MSE", f"{metrics['MSE']:.4f}")
                                
                                # Prediction plot
                                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
                                
                                # Actual vs Predicted
                                ax1.scatter(y_test, y_pred, alpha=0.5, edgecolors='k', linewidth=0.5)
                                ax1.plot([y_test.min(), y_test.max()],
                                        [y_test.min(), y_test.max()],
                                        'r--', lw=2, label='Perfect Prediction')
                                ax1.set_xlabel('Actual Values')
                                ax1.set_ylabel('Predicted Values')
                                ax1.set_title('Actual vs Predicted')
                                ax1.legend()
                                ax1.grid(True, alpha=0.3)
                                
                                # Residuals
                                residuals = y_test - y_pred
                                ax2.scatter(y_pred, residuals, alpha=0.5, edgecolors='k', linewidth=0.5)
                                ax2.axhline(y=0, color='r', linestyle='--', lw=2)
                                ax2.set_xlabel('Predicted Values')
                                ax2.set_ylabel('Residuals')
                                ax2.set_title('Residual Plot')
                                ax2.grid(True, alpha=0.3)
                                
                                plt.tight_layout()
                                st.pyplot(fig)
                                plt.close()
                                
                            else:
                                # Classification metrics
                                y_proba = None
                                try:
                                    y_proba = model.predict_proba(X_test)
                                except:
                                    pass
                                
                                metrics = calculate_classification_metrics(y_test, y_pred, y_proba)
                                
                                st.success("✅ Test evaluation completed!")
                                
                                cols = st.columns(len(metrics))
                                for i, (metric_name, metric_value) in enumerate(metrics.items()):
                                    with cols[i]:
                                        st.metric(metric_name, f"{metric_value:.4f}")
                                
                                # Classification report
                                with st.expander("📋 Detailed Classification Report", expanded=True):
                                    st.text(classification_report(y_test, y_pred))
                                
                                # Confusion matrix
                                st.subheader("🎯 Confusion Matrix")
                                cm = confusion_matrix(y_test, y_pred)
                                
                                fig, ax = plt.subplots(figsize=(8, 6))
                                sns.heatmap(
                                    cm,
                                    annot=True,
                                    fmt='d',
                                    cmap='Blues',
                                    ax=ax,
                                    cbar_kws={'label': 'Count'}
                                )
                                ax.set_xlabel('Predicted')
                                ax.set_ylabel('Actual')
                                ax.set_title('Confusion Matrix')
                                st.pyplot(fig)
                                plt.close()
                                
                except Exception as e:
                    st.error(f"❌ Evaluation error: {e}")
                    logger.error(f"Test evaluation error: {e}")
            
            st.markdown("---")
            
            # Save model
            st.subheader("💾 Save Model")
            
            model_name = st.text_input(
                "Model Name",
                value=f"best_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                help="Enter a name for your model file"
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("💾 Save Model", type="primary", use_container_width=True):
                    try:
                        model = st.session_state['best_model']
                        os.makedirs(MODELS_DIR, exist_ok=True)
                        
                        # Save model
                        model_path = os.path.join(MODELS_DIR, f"{model_name}.joblib")
                        joblib.dump(model, model_path)
                        
                        # Save metadata
                        metadata = st.session_state.get('model_metadata', {})
                        metadata['saved_path'] = model_path
                        save_model_metadata(model_path, metadata)
                        
                        st.success(f"✅ Model saved successfully to:\n`{model_path}`")
                        logger.info(f"Model saved: {model_path}")
                        
                        # Download button
                        with open(model_path, 'rb') as f:
                            st.download_button(
                                label="⬇️ Download Model",
                                data=f,
                                file_name=f"{model_name}.joblib",
                                mime="application/octet-stream"
                            )
                            
                    except Exception as e:
                        st.error(f"❌ Error saving model: {e}")
                        logger.error(f"Model save error: {e}")
            
            with col2:
                if st.button("📄 Export Model Info", use_container_width=True):
                    try:
                        metadata = st.session_state.get('model_metadata', {})
                        
                        info_text = f"""
# Model Information

## Model Details
- **Name:** {metadata.get('model_name', 'N/A')}
- **Task:** {metadata.get('task', 'N/A')}
- **Timestamp:** {metadata.get('timestamp', 'N/A')}

## Performance
- **Original Score:** {metadata.get('original_score', 0):.4f}
- **Tuned Score:** {metadata.get('tuned_score', 0):.4f}

## Hyperparameters
{metadata.get('best_params', {})}

## Training Configuration
- **CV Folds:** {metadata.get('cv_folds', 'N/A')}
- **N Iterations:** {metadata.get('n_iter', 'N/A')}
- **Duration:** {metadata.get('tuning_duration', 0):.2f} seconds

## Features
Total features: {len(metadata.get('feature_cols', []))}
                        """
                        
                        st.download_button(
                            label="⬇️ Download Info",
                            data=info_text,
                            file_name=f"{model_name}_info.txt",
                            mime="text/plain"
                        )
                        
                    except Exception as e:
                        st.error(f"❌ Error exporting info: {e}")

# ===========================
# Footer
# ===========================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <p><strong>SmartML Studio Pro v2.0</strong></p>
    <p>Production-Ready AutoML Platform | Excluding SVR & KNN Models</p>
    <p>© 2024 SmartML Studio. All rights reserved.</p>
</div>
""", unsafe_allow_html=True)