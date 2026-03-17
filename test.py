#!/usr/bin/env python3
"""
================================================================================
ML TRADING STRATEGY PIPELINE - PROFESSIONAL EDITION
================================================================================

A professional ML trading strategy pipeline with:
- Interactive menu for symbol and timeframe selection
- CSV data for training/testing, yfinance data for forward testing
- Advanced feature engineering and selection
- Multi-model training and comparison
- Automatic results saving with model parameters
- Forward testing on live yfinance data (data after CSV ends)

Author: Professional Trading ML Pipeline
Version: 3.2 (CSV Train/Test, yfinance Forward)
License: MIT
================================================================================
"""

import yfinance as yf
import pandas as pd
import numpy as np
import talib as tal
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, TimeSeriesSplit
from sklearn.feature_selection import mutual_info_classif, RFE, VarianceThreshold
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.decomposition import PCA
from sklearn.utils import resample
from datetime import datetime
import warnings
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
import json
import os
import pickle
from pathlib import Path
import sys

warnings.filterwarnings('ignore')

# NOTE ABOUT DEPENDENCIES
# - This script uses: yfinance (market data), pandas/numpy (data handling), TA-Lib (indicators),
#   scikit-learn (ML models + preprocessing), statsmodels (VIF for multicollinearity), and
#   optionally XGBoost/LightGBM/CatBoost/TensorFlow (if installed).
# - The pipeline is designed to run even if optional ML libraries are missing.

# Optional imports for advanced models
HAS_XGBOOST = False
HAS_LIGHTGBM = False
HAS_CATBOOST = False
HAS_TENSORFLOW = False

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    pass

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    pass

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    pass

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization, Input,
        LSTM, GRU, Bidirectional
    )
    from tensorflow.keras import regularizers
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    tf.get_logger().setLevel('ERROR')
    HAS_TENSORFLOW = True
except ImportError:
    pass


class TradingStrategyPipeline:
    """
    Professional ML trading strategy pipeline with interactive menu.
    Uses CSV data only for training (yfinance excluded).
    """
    
    def __init__(self):
        """Initialize the trading strategy pipeline."""
        # Defaults so the pipeline can run without any manual configuration.
        # These are also used as fallbacks if the user inputs invalid menu values.
        self.symbol = 'ETH-USD'
        self.timeframe = '4h'

        # Main working DataFrame (OHLCV + engineered features + target).
        self.df = None

        # Train/Test data for the selected feature set (after scaling).
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        # Forward-test (walk-forward) data. This simulates out-of-sample evaluation
        # on the most recent chunk of data.
        self.X_forward = None
        self.y_forward = None

        # Scalers are fit on training data only, then applied to test/forward.

        # Model registry and evaluation results are stored here.
        self.models = {}
        self.results = {}

        # Track the currently selected best model and its name.
        self.best_model_name = None
        self.best_model = None

        # Predefined configuration (can be overridden via the menu).
        self.config = {
            'test_size': 0.2,
            'random_state': 42,
            'corr_threshold': 0.8,
            'vif_threshold': 8,
            'pca_threshold': 0.95,
            'cv_n_splits': 5,  # Number of splits for TimeSeriesSplit cross-validation
            'early_stopping_rounds': 50,  # Early stopping patience for boosting models

            # =============================
            # Regularization configuration
            # =============================
            # Logistic Regression: use ElasticNet so L1 + L2 are both active.
            # C is inverse of regularization strength (smaller C => stronger regularization).
            'lr_C': 1.0,
            'lr_l1_ratio': 0.5,

            # Linear SVM: train explicit L1 and L2 versions (LinearSVC supports both).
            'svm_C': 1.0,

            # Boosting libraries (when installed): explicit L1/L2 regularization.
            # XGBoost: reg_alpha (L1), reg_lambda (L2)
            'xgb_reg_alpha': 0.1,
            'xgb_reg_lambda': 1.0,
            # LightGBM: reg_alpha (L1), reg_lambda (L2)
            'lgbm_reg_alpha': 0.1,
            'lgbm_reg_lambda': 1.0,

            # Keras models: kernel L1/L2 regularization on Dense/Conv weights.
            # Keep tiny by default to avoid destabilizing training.
            'nn_l1': 1e-6,
            'nn_l2': 1e-6,
        }

        # Created per-run; used by save_results() to persist outputs under results/...
        self.output_dir = None
        
        # CSV base path - timeframe will be inserted dynamically.
        # This allows loading local data for the chosen timeframe.
        self.csv_base_path = r"C:\Users\aram\Downloads\ETH USDT data\ETHUSDT_{timeframe}.csv"
        
        self.timeframe_map = {
            '1m': '1m', '5m': '5m', '15m': '15m', '30m': '30m',
            '1h': '1h', '4h': '4h', '1d': '1d', '1wk': '1wk', '1mo': '1mo'
        }
        
        self.timeframe_periods = {
            '1m': '7d', '5m': '60d', '15m': '60d', '30m': '60d',
            '1h': '730d', '4h': '730d', '1d': 'max', '1wk': 'max', '1mo': 'max'
        }


    def ensure_numpy(self, data):
        """Safely convert pandas objects to numpy arrays."""
        if isinstance(data, (pd.DataFrame, pd.Series)):
            return data.to_numpy()
        return np.asarray(data)
        
    def show_menu(self):
        """Display interactive menu for symbol and timeframe selection."""
        # Simple CLI menu loop (see main())
        # - Option 1 selects symbol/timeframe
        # - Option 2 updates config thresholds
        # - Option 3 runs the full ML pipeline end-to-end
        print("\n" + "=" * 80)
        print("🤖 ML TRADING STRATEGY PIPELINE - PROFESSIONAL EDITION")
        print("=" * 80)
        print("\n1. Select Symbol and Timeframe")
        print("2. Configure Parameters")
        print("3. Run Pipeline")
        print("4. Exit")
        
        choice = input("\nChoose an option (1-4): ").strip()
        return choice
    
    def select_symbol_and_timeframe(self):
        """Interactive selection of symbol and timeframe."""
        # This controls two things:
        # - What ticker yfinance downloads (symbol)
        # - Which CSV file and yfinance interval are used (timeframe)
        print("\n" + "=" * 80)
        print("📊 SYMBOL AND TIMEFRAME SELECTION")
        print("=" * 80)
        
        # Select symbol
        print("\nAvailable symbols:")
        print("  1. ETH-USD (Ethereum)")
        print("  2. BTC-USD (Bitcoin)")
        print("  3. ADA-USD (Cardano)")
        print("  4. SOL-USD (Solana)")
        print("  5. XRP-USD (Ripple)")
        print("  6. Custom symbol")
        
        symbol_choice = input("\nSelect symbol (1-6): ").strip()
        
        if symbol_choice == '1':
            self.symbol = 'ETH-USD'
        elif symbol_choice == '2':
            self.symbol = 'BTC-USD'
        elif symbol_choice == '3':
            self.symbol = 'ADA-USD'
        elif symbol_choice == '4':
            self.symbol = 'SOL-USD'
        elif symbol_choice == '5':
            self.symbol = 'XRP-USD'
        elif symbol_choice == '6':
            self.symbol = input("Enter custom symbol (e.g., ETH-USD): ").strip()
        else:
            print("Invalid choice. Using default: ETH-USD")
            self.symbol = 'ETH-USD'
        
        # Select timeframe
        print("\nAvailable timeframes:")
        print("  1. 1 minute (1m)")
        print("  2. 5 minutes (5m)")
        print("  3. 15 minutes (15m)")
        print("  4. 30 minutes (30m)")
        print("  5. 1 hour (1h)")
        print("  6. 4 hours (4h)")
        print("  7. 1 day (1d)")
        print("  8. 1 week (1wk)")
        print("  9. 1 month (1mo)")
        
        tf_choice = input("\nSelect timeframe (1-9): ").strip()
        
        if tf_choice == '1':
            self.timeframe = '1m'
        elif tf_choice == '2':
            self.timeframe = '5m'
        elif tf_choice == '3':
            self.timeframe = '15m'
        elif tf_choice == '4':
            self.timeframe = '30m'
        elif tf_choice == '5':
            self.timeframe = '1h'
        elif tf_choice == '6':
            self.timeframe = '4h'
        elif tf_choice == '7':
            self.timeframe = '1d'
        elif tf_choice == '8':
            self.timeframe = '1wk'
        elif tf_choice == '9':
            self.timeframe = '1mo'
        else:
            print("Invalid choice. Using default: 4h")
            self.timeframe = '4h'
        
        # Show CSV path that will be used
        csv_path = self.csv_base_path.format(timeframe=self.timeframe)
        
        print(f"\n✅ Selected:")
        print(f"   Symbol: {self.symbol}")
        print(f"   Timeframe: {self.timeframe}")
        print(f"   Data Source: CSV only (yfinance excluded)")
        print(f"   CSV Path: {csv_path}")
        
        return True
    
    def configure_parameters(self, interactive=True):
        """Configure pipeline parameters.

        If interactive=False, keeps predefined defaults (no prompts),
        so the pipeline can be run end-to-end unattended.
        """
        print("\n" + "=" * 80)
        print("⚙️  PARAMETER CONFIGURATION")
        print("=" * 80)

        if not interactive:
            # Non-interactive mode = no prompts. Useful when you run from code or automation.
            print("\n✅ Using predefined configuration:")
            for key, value in self.config.items():
                print(f"   {key}: {value}")
            return True
        
        # Test size
        test_size_input = input(f"\nTest size (default: 0.2): ").strip()
        self.config['test_size'] = float(test_size_input) if test_size_input else 0.2
        
        # Random state
        random_state_input = input(f"Random state (default: 42): ").strip()
        self.config['random_state'] = int(random_state_input) if random_state_input else 42
        
        # Correlation threshold
        corr_threshold_input = input(f"Correlation threshold (default: 0.75): ").strip()
        self.config['corr_threshold'] = float(corr_threshold_input) if corr_threshold_input else 0.75
        
        # VIF threshold
        vif_threshold_input = input(f"VIF threshold (default: 5): ").strip()
        self.config['vif_threshold'] = float(vif_threshold_input) if vif_threshold_input else 5
        
        # PCA variance threshold
        pca_threshold_input = input(f"PCA variance threshold (default: 0.95): ").strip()
        self.config['pca_threshold'] = float(pca_threshold_input) if pca_threshold_input else 0.95

        print("\n✅ Parameters configured:")
        for key, value in self.config.items():
            print(f"   {key}: {value}")
        
        return True
    
    def create_output_directory(self):
        """Create output directory for results."""
        # Each run writes its outputs to a unique timestamped folder under results/.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dir_name = f"{self.symbol.replace('-', '_')}_{self.timeframe}_{timestamp}"
        self.output_dir = Path("results") / dir_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n✅ Output directory created: {self.output_dir}")
        
        return True
    
    def load_csv_data(self, csv_path):
        """Load data from CSV file."""
        # Expected CSV shape:
        # - A datetime-like column (name may vary)
        # - Columns compatible with OHLCV: Open, High, Low, Close, Volume (case-insensitive)
        print(f"\n   📂 Loading CSV: {csv_path}")
        
        df = pd.read_csv(csv_path)
        
        if 'Unnamed: 0' in df.columns:
            df.drop(columns='Unnamed: 0', inplace=True)
        
        # Find date column
        # We try to auto-detect the datetime column to be robust to different exporters.
        date_cols = ['date', 'timestamp', 'time', 'datetime', 'open_time']
        date_col_found = None
        for col in df.columns:
            if col.lower() in date_cols or 'time' in col.lower() or 'date' in col.lower():
                date_col_found = col
                break
        
        if not date_col_found:
            raise ValueError(
                "No datetime column found in CSV. Expected a column like: "
                + ", ".join(date_cols)
                + f". Found columns: {list(df.columns)}"
            )

        df[date_col_found] = pd.to_datetime(df[date_col_found], errors='coerce')
        df = df.dropna(subset=[date_col_found])
        df.set_index(date_col_found, inplace=True)
        df = df.sort_index()
        
        # Standardize column names
        # Normalize varied column names to the canonical OHLCV names used later.
        rename_map = {}
        for col in df.columns:
            cl = col.lower()
            if 'open' in cl and 'time' not in cl: rename_map[col] = 'Open'
            elif cl == 'high': rename_map[col] = 'High'
            elif cl == 'low': rename_map[col] = 'Low'
            elif 'close' in cl and 'time' not in cl: rename_map[col] = 'Close'
            elif 'volume' in cl and 'quote' not in cl: rename_map[col] = 'Volume'
        df.rename(columns=rename_map, inplace=True)
        
        # Select only OHLCV columns
        # Keep only required columns; the rest are ignored.
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        
        # Remove duplicate index entries (keep last occurrence)
        if df.index.duplicated().any():
            dup_count = df.index.duplicated().sum()
            df = df[~df.index.duplicated(keep='last')]
            print(f"   ⚠️  Removed {dup_count} duplicate timestamps")
        
        print(f"   ✅ CSV loaded: {len(df)} rows ({df.index.min()} to {df.index.max()})")
        
        return df
    
    def load_yfinance_data(self):
        """Load data from yfinance."""
        # yfinance returns OHLCV at the chosen interval.
        # `period` is selected to stay within Yahoo's historical limits for intraday timeframes.
        print(f"\n   📡 Loading yfinance: {self.symbol} ({self.timeframe})")
        
        period = self.timeframe_periods.get(self.timeframe, 'max')
        df = yf.Ticker(self.symbol).history(period=period, interval=self.timeframe)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        
        print(f"   ✅ yfinance loaded: {len(df)} rows ({df.index.min()} to {df.index.max()})")
        
        return df
    
    def load_data(self):
        """Load data: CSV for training/testing, and yfinance for forward testing."""
        print("\n" + "=" * 80)
        print("📊 STEP 1: DATA LOADING (CSV FOR TRAIN/TEST, YFINANCE FOR FORWARD)")
        print("=" * 80)

        # 1. Load training/test data from CSV
        csv_path = self.csv_base_path.format(timeframe=self.timeframe)
        try:
            df_csv = self.load_csv_data(csv_path)
            if df_csv.index.tz is None:
                df_csv.index = df_csv.index.tz_localize('UTC')
            else:
                df_csv.index = df_csv.index.tz_convert('UTC')
            self.df = df_csv
            print(f"\n✅ Training dataset (CSV): {self.df.shape[0]} rows")
            print(f"   Date range: {self.df.index.min()} to {self.df.index.max()}")
        except Exception as e:
            print(f"   ❌ CRITICAL: CSV loading failed: {str(e)}")
            print(f"   📝 Expected path: {csv_path}")
            raise

        # 2. Load forward testing data from yfinance
        print("\n   📡 Loading yfinance data for forward testing...")
        try:
            df_yf = self.load_yfinance_data()
            if df_yf.index.tz is None:
                df_yf.index = df_yf.index.tz_localize('UTC')
            else:
                df_yf.index = df_yf.index.tz_convert('UTC')
            
            # Filter yfinance data to only include dates AFTER the CSV data ends
            csv_end_date = self.df.index.max()
            df_yf_forward = df_yf[df_yf.index > csv_end_date]
            
            if len(df_yf_forward) == 0:
                print(f"   ⚠️  No yfinance data found after CSV end date ({csv_end_date}).")
                print(f"   ⚠️  WARNING: Forward testing will not be possible!")
                print(f"   💡 Suggestion: Update your CSV data or ensure yfinance has data after {csv_end_date}")
                self.df_forward_raw = pd.DataFrame()
            elif len(df_yf_forward) < 50:
                print(f"   ⚠️  WARNING: Only {len(df_yf_forward)} forward samples available (recommended: 50+)")
                print(f"   💡 Forward test results may be unreliable with small sample size.")
                self.df_forward_raw = df_yf_forward
                print(f"   ✅ Forward dataset (yfinance): {self.df_forward_raw.shape[0]} rows")
                print(f"      Date range: {self.df_forward_raw.index.min()} to {self.df_forward_raw.index.max()}")
            else:
                self.df_forward_raw = df_yf_forward
                print(f"   ✅ Forward dataset (yfinance): {self.df_forward_raw.shape[0]} rows")
                print(f"      Date range: {self.df_forward_raw.index.min()} to {self.df_forward_raw.index.max()}")
        except Exception as e:
            print(f"   ⚠️  yfinance loading failed: {str(e)}. Forward testing will be skipped.")
            print(f"   ⚠️  WARNING: Models will be evaluated on test set only - no out-of-sample validation!")
            self.df_forward_raw = pd.DataFrame()

        return True
    
    def calculate_indicators(self, input_df=None):
        """Calculate technical indicators.
        
        Args:
            input_df: Optional DataFrame to calculate indicators on. If None, uses self.df.
                     When provided, returns the processed DataFrame without modifying self.df.
        """
        is_forward_data = input_df is not None
        
        if not is_forward_data:
            print("\n" + "=" * 80)
            print("📈 STEP 2: TECHNICAL INDICATORS")
            print("=" * 80)
            df = self.df.copy()
        else:
            df = input_df.copy()
        
        # Target Variable
        # `return` is the bar-to-bar percentage change.
        # `target` is a 1/0 label: whether the *next* bar return is positive.
        # This makes the problem a binary classification task: "will price go up next bar?"
        df["return"] = df["Close"].pct_change()
        df["target"] = (df["return"].shift(-1) > 0).astype(int)
        
        # Trend Indicators
        # Trend indicators try to capture direction/persistence.
        df["EMA_20"] = tal.EMA(df["Close"], timeperiod=20)
        df["SAR"] = tal.SAR(df['High'], df['Low'], acceleration=0.02, maximum=0.2)
        
        # Momentum Indicators
        # Momentum indicators capture speed/strength of recent moves.
        df["RSI_20"] = tal.RSI(df["Close"], timeperiod=20)
        df["ROC_10"] = df["Close"].pct_change(10)
        df['CCI_20'] = tal.CCI(df['High'], df['Low'], df['Close'], timeperiod=20)
        df['MACD'], df['MACD_signal'], df['MACD_hist'] = tal.MACD(df['Close'])
        
        # Volatility Indicators
        # Volatility indicators capture how "wide" price swings are.
        df["ATR_14"] = tal.ATR(df['High'], df['Low'], df['Close'], timeperiod=14)
        sma = df["Close"].rolling(20).mean()
        std = df["Close"].rolling(20).std()
        df["BB_upper"] = sma + (std * 2)
        df["BB_lower"] = sma - (std * 2)
        df["BW_20"] = (df["BB_upper"] - df["BB_lower"]) / sma
        
        # SMA features (Simple Moving Averages at different periods)
        df["SMA_10"] = df["Close"].rolling(10).mean()   # Short-term trend
        df["SMA_20"] = sma                               # Medium-term trend (reuse existing)
        df["SMA_50"] = df["Close"].rolling(50).mean()   # Long-term trend
        
        # STD features (Standard Deviation - volatility measure)
        df["STD_10"] = df["Close"].rolling(10).std()    # Short-term volatility

        
        df["STD_20"] = std                               # Medium-term volatility (reuse existing)
        
        # Volume Indicator (Chaikin Money Flow)
        # CMF approximates buy/sell pressure using close location within the bar.
        # NOTE: Using 20-period instead of 50 to reduce data loss from NaN rows.
        df['MF'] = (((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low'])) * df['Volume']
        df["CMF_20"] = df['MF'].rolling(window=20).sum() / df['Volume'].rolling(window=20).sum()
        df.drop(columns=['MF'], inplace=True)
        
        # Price-based Indicators
        # Log returns are often more stable for ML models than raw returns.
        df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
        # Lag features let models use recent history directly.
        for i in range(1, 6):
            df[f"Lag_{i}"] = df["return"].shift(i)
        
        # Volume lag features (previous 2 volumes)
        df["Volume_lag1"] = df["Volume"].shift(1)
        df["Volume_lag2"] = df["Volume"].shift(2)
        
        # Drop unnecessary columns
        # Keep Close, Open, Volume for full features set.
        df.drop(columns=['High', 'Low', 'BB_upper' ], inplace=True, errors='ignore')
        
        # ========== DATA LOSS DIAGNOSTIC ==========
        # Show exactly how many rows have NaN in each column before dropping
        rows_before_dropna = len(df)
        nan_counts = df.isna().sum()
        nan_cols = nan_counts[nan_counts > 0].sort_values(ascending=False)
        
        if not is_forward_data:
            print(f"\n⚠️  DATA LOSS DIAGNOSTIC:")
            print(f"   Rows before dropna: {rows_before_dropna}")
        
        # ========== REMOVE FEATURES WITH >5% NaN ==========
        # If a feature has more than 5% NaN values, delete it instead of losing those rows
        nan_threshold_pct = 0.05  # 5% threshold
        nan_threshold_rows = int(rows_before_dropna * nan_threshold_pct)
        
        cols_to_drop = []
        if len(nan_cols) > 0:
            if not is_forward_data:
                print(f"   Columns with NaN values (and count):")
            for col, count in nan_cols.items():
                pct = count / rows_before_dropna * 100
                if count > nan_threshold_rows:
                    if not is_forward_data:
                        print(f"      - {col}: {count} NaN rows ({pct:.1f}%) ❌ REMOVING (>{nan_threshold_pct*100:.0f}% threshold)")
                    cols_to_drop.append(col)
                else:
                    if not is_forward_data:
                        print(f"      - {col}: {count} NaN rows ({pct:.1f}%) ✅ keeping")
        
        # Drop high-NaN columns
        if cols_to_drop:
            if not is_forward_data:
                print(f"\n   🗑️  Removing {len(cols_to_drop)} feature(s) with >{nan_threshold_pct*100:.0f}% NaN: {cols_to_drop}")
            df.drop(columns=cols_to_drop, inplace=True)
            # Recalculate NaN stats after removing problematic columns
            nan_counts_after = df.isna().sum()
            max_nan_after = int(nan_counts_after.max()) if nan_counts_after.max() > 0 else 0
            if not is_forward_data:
                print(f"   → After removing high-NaN features, max NaN in any column: {max_nan_after}")
        else:
            max_nan_after = int(nan_cols.max()) if len(nan_cols) > 0 else 0
            if not is_forward_data:
                print(f"   → No features exceed {nan_threshold_pct*100:.0f}% NaN threshold")
                print(f"   → Expected rows lost to dropna: ~{max_nan_after} (largest lookback period)")
        
        # For forward data, just return the processed DataFrame
        if is_forward_data:
            return df.dropna()
        
        # Drop rows with NaNs introduced by indicators / shifts.
        self.df = df.dropna()
        rows_after_dropna = len(self.df)
        
        print(f"   Rows after dropna: {rows_after_dropna}")
        print(f"   ❌ Rows lost in this step: {rows_before_dropna - rows_after_dropna} ({(rows_before_dropna - rows_after_dropna) / rows_before_dropna * 100:.1f}%)")
        
        print(f"\n✅ Indicators added. DataFrame shape: {self.df.shape}")
        print(f"   Features: {self.df.columns.tolist()}")
        
        # ========== PROCESS FORWARD DATA (yfinance) ==========
        if hasattr(self, 'df_forward_raw') and not self.df_forward_raw.empty:
            print(f"\n   📡 Applying same indicators to forward data (yfinance)...")
            df_fwd = self.calculate_indicators(self.df_forward_raw.copy())
            
            # Ensure forward data has same columns as training data
            missing_cols = set(self.df.columns) - set(df_fwd.columns)
            extra_cols = set(df_fwd.columns) - set(self.df.columns)
            
            if missing_cols:
                print(f"   ⚠️  Forward data missing columns: {missing_cols}")
            if extra_cols:
                df_fwd = df_fwd.drop(columns=list(extra_cols), errors='ignore')
            
            # Align columns to match training data
            df_fwd = df_fwd[[col for col in self.df.columns if col in df_fwd.columns]]
            
            self.df_forward = df_fwd.dropna()
            print(f"   ✅ Forward data processed: {self.df_forward.shape[0]} rows after dropna")
        else:
            self.df_forward = pd.DataFrame()
            print(f"\n   ℹ️  No forward data to process.")
        
        return True
    
    
    


    def feature_selection(self):
        """Perform feature selection using PCA and VIF."""
        print("\n" + "=" * 80)
        print("🔧 STEP 3: FEATURE ENGINEERING & SELECTION")
        print("=" * 80)
        
        # Separate target
        # y is the label. X_full is the raw feature matrix before selection steps.
        # X_full includes Close, Open, Volume and Volume lags for richer feature set.
        y = self.df["target"]
        X_full = self.df.drop(columns=["target", "return"], errors='ignore')
        
        print(f"✅ X_full shape: {X_full.shape}")
        print(f"   Features: {X_full.columns.tolist()}")
        
        # Correlation-based filtering
        # Remove redundant features that are highly correlated (multicollinearity risk).
        def filter_correlated_features(X, threshold=0.75):
            corr_matrix = X.corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
            return X.drop(columns=to_drop), to_drop
        
        X_filtered, dropped = filter_correlated_features(X_full, self.config['corr_threshold'])
        print(f"✅ Correlation filtering: {len(dropped)} features removed")
        print(f"   X_selected shape: {X_filtered.shape}")
        
        # VIF filtering
        # VIF (Variance Inflation Factor) flags linear multicollinearity.
        # High VIF means a feature is explainable by other features.
        def calculate_vif(X):
            """Calculate the Variance Inflation Factor (VIF) for each feature."""
            # Add constant for intercept, but compute VIF only for the original features
            # (excluding the constant) so lengths match X.columns.
            X_with_const = add_constant(X)
            vif_values = [
                variance_inflation_factor(X_with_const.values, i)
                for i in range(1, X_with_const.shape[1])
            ]
            return pd.DataFrame({"Feature": X.columns, "VIF": vif_values})
        
        print("\n🔍 Applying VIF filtering...")
        vif_data = calculate_vif(X_filtered)
        print(f"✅ VIF data:\n{vif_data}")
        
        # Apply VIF threshold (remove features with VIF higher than threshold)
        # Keep the feature set leaner/stabler by removing high-VIF columns.
        high_vif_features = vif_data[vif_data["VIF"] > self.config['vif_threshold']]
        if not high_vif_features.empty:
            print(f"\n⚠️ Features with high VIF (greater than {self.config['vif_threshold']}):")
            print(high_vif_features)
            # Drop the features with high VIF
            X_filtered = X_filtered.drop(columns=high_vif_features["Feature"].tolist())
            print(f"✅ Features with high VIF removed: {high_vif_features.shape[0]}")
        else:
            print(f"\n✅ No features removed due to high VIF.")
        
        # PCA for feature reduction
        # PCA projects features into orthogonal components.
        # Here we keep enough components to explain `pca_threshold` of variance.
        print("\n🧮 Applying PCA for dimensionality reduction...")
        pca = PCA(n_components=self.config['pca_threshold'])
        X_pca = pca.fit_transform(X_filtered)
        print(f"✅ PCA applied: {X_pca.shape[1]} components selected")

        # (Plotting removed) You can still inspect explained variance numerically if needed:
        # print(np.cumsum(pca.explained_variance_ratio_))
        
        # Store PCA transformed data
        self.X_pca = X_pca
        
        # Store both X (selected) and X_full for dual training
        # - self.X: correlation/VIF filtered features
        # - self.X_full: original features (minus label columns)
        # Some models might perform better with full features, so we train both.
        self.X = X_filtered.copy()
        self.X_full = X_full.copy()
        self.y = y
        
        # Store feature column names for saving and inference
        self.X_columns = list(self.X.columns)
        self.X_full_columns = list(self.X_full.columns)
        
        # ========== PROCESS FORWARD DATA (yfinance) ==========
        if hasattr(self, 'df_forward') and not self.df_forward.empty:
            print(f"\n   📡 Applying same feature selection to forward data...")
            
            y_forward = self.df_forward["target"]
            X_full_forward = self.df_forward.drop(columns=["target", "return"], errors='ignore')
            
            # Use same selected columns (from correlation/VIF filtering)
            available_cols = [col for col in self.X_columns if col in X_full_forward.columns]
            X_forward = X_full_forward[available_cols].copy()
            
            # Store forward features
            self.X_forward_raw = X_forward.copy()
            self.X_full_forward_raw = X_full_forward[[col for col in self.X_full_columns if col in X_full_forward.columns]].copy()
            self.y_forward_raw = y_forward.copy()
            
            print(f"   ✅ Forward data features prepared: X={self.X_forward_raw.shape}, X_full={self.X_full_forward_raw.shape}")
        else:
            self.X_forward_raw = pd.DataFrame()
            self.X_full_forward_raw = pd.DataFrame()
            self.y_forward_raw = pd.Series(dtype=int)
            print(f"\n   ℹ️  No forward data to process for feature selection.")

        return True


    
    def split_and_scale(self):
        """Split data and apply Z-score normalization for both X and X_full.
        
        - Train/Test: 100% of CSV data
        - Forward: yfinance data (fetched separately)
        """
        print("\n" + "=" * 80)
        print("📊 STEP 4: TRAIN/TEST SPLIT & NORMALIZATION")
        print("=" * 80)
        
        # --- X (selected features) ---
        # Use ALL CSV data for train/test split (no forward reservation from CSV)
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, 
            test_size=self.config['test_size'], 
            random_state=self.config['random_state'], 
            shuffle=False
        )

        # IMPORTANT: shuffle=False keeps time ordering (no leakage from future into past).
        
        # Normalize data using train mean/std (no StandardScaler)
        X_mean = X_train.mean()
        X_std = X_train.std().replace(0, 1)  # Avoid division by zero
        self.X_train = (X_train - X_mean) / X_std
        self.X_test = (X_test - X_mean) / X_std
        
        # Store scalers in config for saving
        self.config['scaler_mean'] = X_mean.to_dict()
        self.config['scaler_std'] = X_std.to_dict()
        
        # Store scaler as dict for pickling at save time
        self.scaler = {'mean': X_mean, 'std': X_std}
        
        self.y_train = y_train
        self.y_test = y_test
        
        # Forward data from yfinance
        if hasattr(self, 'X_forward_raw') and not self.X_forward_raw.empty:
            self.X_forward = (self.X_forward_raw.reindex(columns=self.X_train.columns, fill_value=0) - X_mean) / X_std
            self.X_forward = self.X_forward[self.X_train.columns]  # Ensure exact column order
            self.y_forward = self.y_forward_raw
            self.forward_index = self.X_forward.index
        else:
            self.X_forward = pd.DataFrame()
            self.y_forward = pd.Series(dtype=int)
            self.forward_index = pd.Index([])
        
        # --- X_full (all features) ---
        X_full_train, X_full_test, _, _ = train_test_split(
            self.X_full, self.y, 
            test_size=self.config['test_size'], 
            random_state=self.config['random_state'], 
            shuffle=False
        )
        
        # Normalize full feature set using train mean/std
        X_full_mean = X_full_train.mean()
        X_full_std = X_full_train.std().replace(0, 1)  # Avoid division by zero
        self.X_full_train = (X_full_train - X_full_mean) / X_full_std
        self.X_full_test = (X_full_test - X_full_mean) / X_full_std
        
        # Store full scalers in config for saving
        self.config['scaler_full_mean'] = X_full_mean.to_dict()
        self.config['scaler_full_std'] = X_full_std.to_dict()
        
        # Store full scaler as dict for pickling at save time
        self.scaler_full = {'mean': X_full_mean, 'std': X_full_std}
        
        # Forward data from yfinance (full features)
        if hasattr(self, 'X_full_forward_raw') and not self.X_full_forward_raw.empty:
            self.X_full_forward = (self.X_full_forward_raw.reindex(columns=self.X_full_train.columns, fill_value=0) - X_full_mean) / X_full_std
            self.X_full_forward = self.X_full_forward[self.X_full_train.columns]  # Ensure exact column order
            self.forward_index_full = self.X_full_forward.index
        else:
            self.X_full_forward = pd.DataFrame()
            self.forward_index_full = pd.Index([])
        
        print(f"\n📊 DATA SPLIT BREAKDOWN:")
        print(f"   CSV data (train+test): {len(self.X)} samples")
        print(f"   ├─ Training set ({(1-self.config['test_size'])*100:.0f}%): {len(X_train)} samples")
        print(f"   └─ Test set ({self.config['test_size']*100:.0f}%): {len(X_test)} samples")
        print(f"   Forward data (yfinance): {len(self.X_forward)} samples")
        
        print(f"\n✅ X (selected) - Train: {len(X_train)}, Test: {len(X_test)}, Forward: {len(self.X_forward)}")
        print(f"✅ X_full - Train: {len(X_full_train)}, Test: {len(X_full_test)}, Forward: {len(self.X_full_forward)}")
        
        # --- TimeSeriesSplit Cross-Validation (for variance estimation) ---
        n_splits = self.config.get('cv_n_splits', 5)
        if len(self.X_train) > n_splits * 10:  # Only run if enough data
            print(f"\n🔄 Running TimeSeriesSplit Cross-Validation ({n_splits} splits)...")
            tscv = TimeSeriesSplit(n_splits=n_splits)
            
            # Quick CV with LogisticRegression as baseline
            baseline_model = LogisticRegression(max_iter=1000, random_state=self.config['random_state'])
            
            try:
                cv_scores = cross_val_score(baseline_model, self.X_train, self.y_train, cv=tscv, scoring='accuracy')
                self.cv_scores = cv_scores
                print(f"   CV Accuracy (Logistic Regression baseline):")
                print(f"   ├─ Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
                print(f"   └─ Fold scores: {[f'{s:.4f}' for s in cv_scores]}")
                
                # Store CV info for later analysis
                self.config['cv_mean_accuracy'] = float(cv_scores.mean())
                self.config['cv_std_accuracy'] = float(cv_scores.std())
            except Exception as e:
                print(f"   ⚠️  CV failed: {str(e)}")
                self.cv_scores = None
        else:
            print(f"\n⚠️  Skipping TimeSeriesSplit CV (not enough training samples: {len(self.X_train)})")
            self.cv_scores = None
        
        return True

    def report_last_forward_predictions(self, n: int = 3):
        """Print the last `n` forward samples with probability, prediction, and actual target."""
        # This is a quick sanity check to see how the chosen best model behaves
        # on the most recent bars (the end of the forward-test window).
        if not getattr(self, 'best_model_name', None):
            print("\n⚠️  No best model selected yet; skipping last-forward prediction report.")
            return False

        model_info = self.best_model
        model = model_info['model']
        feature_set = model_info.get('feature_set', 'X')
        model_type = model_info.get('type', 'sklearn')

        if feature_set == 'X':
            X_fwd = self.X_forward
        else:
            X_fwd = self.X_full_forward

        if len(self.y_forward) == 0:
            print("\n⚠️  Forward set is empty; skipping last-forward prediction report.")
            return False

        n = int(n)
        n = max(1, min(n, len(self.y_forward)))
        y_last = self.y_forward.iloc[-n:]
        X_last = X_fwd[-n:]

        probs = None
        preds = None

        # Prepare input - always convert to numpy for consistent behavior
        X_last_np = self.ensure_numpy(X_last)
        
        try:
            if model_type == 'keras':
                # Keras models return probabilities; we apply a 0.5 threshold.
                # LSTM and CNN models need 3D input: (samples, timesteps, features)
                if 'CNN' in self.best_model_name or 'LSTM' in self.best_model_name:
                    X_last_in = X_last_np.reshape((X_last_np.shape[0], X_last_np.shape[1], 1))
                else:
                    X_last_in = X_last_np
                probs = model.predict(X_last_in, verbose=0).astype(float).flatten()
                preds = (probs > 0.5).astype(int)
            else:
                # sklearn models: use predict_proba when available; otherwise fall back to predict().
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba(X_last_np)[:, 1].astype(float)
                    preds = (probs > 0.5).astype(int)
                else:
                    preds = model.predict(X_last_np)
        except Exception as e:
            print(f"\n⚠️  Could not compute probabilities for last forward samples: {str(e)}")
            # Use proper input format for fallback prediction
            try:
                if model_type == 'keras':
                    # LSTM and CNN models need 3D input
                    if 'CNN' in self.best_model_name or 'LSTM' in self.best_model_name:
                        X_fallback = X_last_np.reshape((X_last_np.shape[0], X_last_np.shape[1], 1))
                    else:
                        X_fallback = X_last_np
                else:
                    X_fallback = X_last_np
                preds = model.predict(X_fallback) if hasattr(model, 'predict') else None
                if preds is not None:
                    preds = (preds.flatten() > 0.5).astype(int) if model_type == 'keras' else preds
            except Exception as e2:
                print(f"   ⚠️  Fallback prediction also failed: {str(e2)}")
                preds = None

        print("\n" + "-" * 80)
        print(f"📌 LAST {n} FORWARD SAMPLES — {self.best_model_name} (feature_set={feature_set})")
        print("-" * 80)
        for i, (ts, actual) in enumerate(y_last.items()):
            pred_i = int(preds[i]) if preds is not None else None
            if probs is None:
                prob_i = None
                prob_str = "N/A"
            else:
                prob_i = float(probs[i])
                prob_str = f"{prob_i:.4f}"
            print(f"{ts} | prob(up)= {prob_str} | pred= {pred_i} | actual= {int(actual)}")

        return True

    def _get_forward_probabilities_up(self):
        """Return (timestamps, prob_up, actuals) for the best model on forward data.

        - prob_up is the model's estimated probability for class 1 ("up next bar") when available.
        - If the model does not support calibrated probabilities, returns (timestamps, None, actuals).
        """
        if not getattr(self, 'best_model_name', None):
            return None, None, None

        model_info = self.best_model
        model = model_info['model']
        feature_set = model_info.get('feature_set', 'X')
        model_type = model_info.get('type', 'sklearn')

        X_fwd = self.X_forward if feature_set == 'X' else self.X_full_forward
        y_fwd = self.y_forward
        timestamps = y_fwd.index
        X_fwd_np = self.ensure_numpy(X_fwd)

        try:
            # Keras binary classifiers typically output probabilities already.
            if model_type == 'keras':
                # LSTM and CNN models need 3D input: (samples, timesteps, features)
                if 'CNN' in self.best_model_name or 'LSTM' in self.best_model_name:
                    X_in = X_fwd_np.reshape((X_fwd_np.shape[0], X_fwd_np.shape[1], 1))
                else:
                    X_in = X_fwd_np
                prob_up = model.predict(X_in, verbose=0).astype(float).flatten()
                return timestamps, prob_up, y_fwd

            # sklearn: prefer predict_proba() if available.
            if hasattr(model, 'predict_proba'):
                prob_up = model.predict_proba(X_fwd_np)[:, 1].astype(float)
                return timestamps, prob_up, y_fwd

            # If only decision_function is available, we can provide an *uncalibrated* probability-like score.
            if hasattr(model, 'decision_function'):
                scores = model.decision_function(X_fwd_np)
                # Logistic squashing gives a (0,1) value but it is NOT calibrated.
                prob_up = 1.0 / (1.0 + np.exp(-scores))
                return timestamps, prob_up.astype(float), y_fwd
        except Exception:
            pass

        return timestamps, None, y_fwd

    def report_high_confidence_forward_trades(self, long_threshold: float = 0.55, short_threshold: float = 0.40):
        """Report performance of the best model on forward data using only high-confidence trades.

        Interpretation:
        - LONG trade: when prob(up) >= long_threshold  -> win if actual == 1
        - SHORT trade: when prob(up) < short_threshold -> win if actual == 0 (price went down)
        """
        if not getattr(self, 'best_model_name', None):
            print("\n⚠️  No best model selected yet; skipping high-confidence forward trade report.")
            return False

        if len(self.y_forward) == 0:
            print("\n⚠️  Forward set is empty; skipping high-confidence forward trade report.")
            return False

        long_threshold = float(long_threshold)
        short_threshold = float(short_threshold)
        timestamps, prob_up, y_fwd = self._get_forward_probabilities_up()
        if prob_up is None:
            print("\n⚠️  Best model does not provide probabilities; cannot filter trades by probability threshold.")
            print(f"   Best model: {self.best_model_name}")
            return False

        prob_up = np.asarray(prob_up, dtype=float)
        y_true = y_fwd.values.astype(int)
        total_fwd = int(len(y_true))
        timestamps_arr = np.asarray(timestamps)

        print("\n" + "=" * 80)
        print("🎯 HIGH-CONFIDENCE FORWARD TRADES (BEST MODEL)")
        print("=" * 80)
        print(f"Best model: {self.best_model_name}")
        print(f"Forward samples: {total_fwd}")

        # ========== LONG TRADES ==========
        long_mask = prob_up >= long_threshold
        long_count = int(long_mask.sum())
        print("\n" + "-" * 60)
        print(f"📈 LONG TRADES: prob(up) >= {long_threshold:.2f}")
        print("-" * 60)
        print(f"Trades taken: {long_count} ({(long_count / total_fwd * 100.0):.2f}% of forward bars)")

        if long_count > 0:
            long_actuals = y_true[long_mask]
            long_wins = int((long_actuals == 1).sum())
            long_losses = int((long_actuals == 0).sum())
            long_hit_rate = long_wins / long_count
            long_probs = prob_up[long_mask]
            long_ts = timestamps_arr[long_mask]

            print(f"- Wins (actual up): {long_wins}")
            print(f"- Losses (actual down): {long_losses}")
            print(f"- Accuracy (hit-rate): {long_hit_rate:.4f}")
            print(f"- Avg prob(up): {float(np.mean(long_probs)):.4f}")
            print(f"- Min/Max prob(up): {float(np.min(long_probs)):.4f} / {float(np.max(long_probs)):.4f}")

            n_show = min(5, long_count)
            print(f"\nExamples (first {n_show} long trades)")
            for i in range(n_show):
                print(f"  {long_ts[i]} | prob(up)= {long_probs[i]:.4f} | actual= {int(long_actuals[i])}")
        else:
            long_wins, long_losses, long_hit_rate = 0, 0, 0.0
            print("⚠️  No long trades met the threshold.")

        # ========== SHORT TRADES ==========
        short_mask = prob_up < short_threshold
        short_count = int(short_mask.sum())
        print("\n" + "-" * 60)
        print(f"📉 SHORT TRADES: prob(up) < {short_threshold:.2f}")
        print("-" * 60)
        print(f"Trades taken: {short_count} ({(short_count / total_fwd * 100.0):.2f}% of forward bars)")

        if short_count > 0:
            short_actuals = y_true[short_mask]
            # For shorts, a "win" is when price went DOWN (actual == 0)
            short_wins = int((short_actuals == 0).sum())
            short_losses = int((short_actuals == 1).sum())
            short_hit_rate = short_wins / short_count
            short_probs = prob_up[short_mask]
            short_ts = timestamps_arr[short_mask]

            print(f"- Wins (actual down): {short_wins}")
            print(f"- Losses (actual up): {short_losses}")
            print(f"- Accuracy (hit-rate): {short_hit_rate:.4f}")
            print(f"- Avg prob(up): {float(np.mean(short_probs)):.4f}")
            print(f"- Min/Max prob(up): {float(np.min(short_probs)):.4f} / {float(np.max(short_probs)):.4f}")

            n_show = min(5, short_count)
            print(f"\nExamples (first {n_show} short trades)")
            for i in range(n_show):
                print(f"  {short_ts[i]} | prob(up)= {short_probs[i]:.4f} | actual= {int(short_actuals[i])}")
        else:
            short_wins, short_losses, short_hit_rate = 0, 0, 0.0
            print("⚠️  No short trades met the threshold.")

        # ========== COMBINED STATS ==========
        total_trades = long_count + short_count
        total_wins = long_wins + short_wins
        total_losses = long_losses + short_losses
        combined_hit_rate = total_wins / total_trades if total_trades > 0 else 0.0

        print("\n" + "-" * 60)
        print("📊 COMBINED (LONG + SHORT)")
        print("-" * 60)
        print(f"Total trades: {total_trades} ({(total_trades / total_fwd * 100.0):.2f}% of forward bars)")
        print(f"Total wins: {total_wins}")
        print(f"Total losses: {total_losses}")
        print(f"Combined accuracy (hit-rate): {combined_hit_rate:.4f}")

        # Store the report data so it can be saved later if desired.
        self.high_confidence_report = {
            'long_threshold': long_threshold,
            'short_threshold': short_threshold,
            'forward_samples': total_fwd,
            'long': {
                'trade_count': long_count,
                'wins': long_wins,
                'losses': long_losses,
                'hit_rate': float(long_hit_rate) if long_count else None,
            },
            'short': {
                'trade_count': short_count,
                'wins': short_wins,
                'losses': short_losses,
                'hit_rate': float(short_hit_rate) if short_count else None,
            },
            'combined': {
                'trade_count': total_trades,
                'wins': total_wins,
                'losses': total_losses,
                'hit_rate': float(combined_hit_rate) if total_trades else None,
            },
        }

        return True
    
    def _build_nn_model(self, input_dim):
        """Build a simple Neural Network model."""
        # Simple feed-forward binary classifier used when TensorFlow is available.
        if not HAS_TENSORFLOW:
            return None

        # Apply L1+L2 regularization to model weights (kernel). This is the NN equivalent
        # of L1/L2 penalties used in linear models.
        l1 = float(self.config.get('nn_l1', 0.0) or 0.0)
        l2 = float(self.config.get('nn_l2', 0.0) or 0.0)
        kernel_reg = regularizers.l1_l2(l1=l1, l2=l2) if (l1 > 0 or l2 > 0) else None

        model = Sequential([
            Input(shape=(input_dim,)),
            Dense(128, activation='relu', kernel_regularizer=kernel_reg),
            Dropout(0.3),
            Dense(64, activation='relu', kernel_regularizer=kernel_reg),
            Dropout(0.3),
            Dense(32, activation='relu', kernel_regularizer=kernel_reg),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
        return model
    
  
    
    def _build_lion_model(self, input_dim):
        """Build Lion optimizer model (deep NN with advanced architecture)."""
        # Despite the name, this uses Adam as a fallback.
        # (True Lion optimizer would require tensorflow-addons.)
        if not HAS_TENSORFLOW:
            return None

        # L1/L2 regularization on Dense kernels.
        l1 = float(self.config.get('nn_l1', 0.0) or 0.0)
        l2 = float(self.config.get('nn_l2', 0.0) or 0.0)
        kernel_reg = regularizers.l1_l2(l1=l1, l2=l2) if (l1 > 0 or l2 > 0) else None

        model = Sequential([
            Input(shape=(input_dim,)),
            Dense(256, activation='relu', kernel_regularizer=kernel_reg),
            BatchNormalization(),
            Dropout(0.3),
            Dense(128, activation='relu', kernel_regularizer=kernel_reg),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation='relu', kernel_regularizer=kernel_reg),
            BatchNormalization(),
            Dropout(0.2),
            Dense(32, activation='relu', kernel_regularizer=kernel_reg),
            Dense(1, activation='sigmoid')
        ])
        # Use Adam as fallback (Lion requires tensorflow-addons)
        model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def _build_lstm_model(self, input_shape):
        """Build an LSTM model for sequence prediction.
        
        LSTM (Long Short-Term Memory) is specialized for learning temporal dependencies
        in sequential data. Better suited for time series than regular Dense layers.
        
        Args:
            input_shape: tuple (timesteps, features) for LSTM input
        """
        if not HAS_TENSORFLOW:
            return None

        l1 = float(self.config.get('nn_l1', 0.0) or 0.0)
        l2 = float(self.config.get('nn_l2', 0.0) or 0.0)
        kernel_reg = regularizers.l1_l2(l1=l1, l2=l2) if (l1 > 0 or l2 > 0) else None
        recurrent_reg = regularizers.l1_l2(l1=l1, l2=l2) if (l1 > 0 or l2 > 0) else None

        model = Sequential([
            Input(shape=input_shape),
            # Bidirectional LSTM learns patterns in both forward and backward directions
            Bidirectional(LSTM(64, return_sequences=True, kernel_regularizer=kernel_reg, recurrent_regularizer=recurrent_reg)),
            Dropout(0.3),
            Bidirectional(LSTM(32, return_sequences=False, kernel_regularizer=kernel_reg, recurrent_regularizer=recurrent_reg)),
            Dropout(0.3),
            Dense(32, activation='relu', kernel_regularizer=kernel_reg),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def _build_gru_model(self, input_shape):
        """Build a GRU model for sequence prediction.
        
        GRU (Gated Recurrent Unit) is similar to LSTM but with fewer parameters,
        making it faster to train while still capturing temporal dependencies.
        
        Args:
            input_shape: tuple (timesteps, features) for GRU input
        """
        if not HAS_TENSORFLOW:
            return None

        l1 = float(self.config.get('nn_l1', 0.0) or 0.0)
        l2 = float(self.config.get('nn_l2', 0.0) or 0.0)
        kernel_reg = regularizers.l1_l2(l1=l1, l2=l2) if (l1 > 0 or l2 > 0) else None
        recurrent_reg = regularizers.l1_l2(l1=l1, l2=l2) if (l1 > 0 or l2 > 0) else None

        model = Sequential([
            Input(shape=input_shape),
            # Bidirectional GRU for learning patterns in both directions
            Bidirectional(GRU(64, return_sequences=True, kernel_regularizer=kernel_reg, recurrent_regularizer=recurrent_reg)),
            Dropout(0.3),
            Bidirectional(GRU(32, return_sequences=False, kernel_regularizer=kernel_reg, recurrent_regularizer=recurrent_reg)),
            Dropout(0.3),
            Dense(32, activation='relu', kernel_regularizer=kernel_reg),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def _build_lstm_attention_model(self, input_shape):
        """Build an LSTM model with attention mechanism for sequence prediction.
        
        Combines LSTM with self-attention to focus on the most important timesteps.
        """
        if not HAS_TENSORFLOW:
            return None

        l1 = float(self.config.get('nn_l1', 0.0) or 0.0)
        l2 = float(self.config.get('nn_l2', 0.0) or 0.0)
        kernel_reg = regularizers.l1_l2(l1=l1, l2=l2) if (l1 > 0 or l2 > 0) else None

        # Using functional API for attention
        from tensorflow.keras.layers import Attention, Concatenate
        from tensorflow.keras.models import Model

        inputs = Input(shape=input_shape)
        
        # LSTM encoder
        lstm_out = LSTM(64, return_sequences=True, kernel_regularizer=kernel_reg)(inputs)
        lstm_out = Dropout(0.3)(lstm_out)
        
        # Self-attention layer
        attention_out = Attention()([lstm_out, lstm_out])
        
        # Combine attention with LSTM output
        combined = Concatenate()([lstm_out, attention_out])
        
        # Final LSTM layer
        lstm_final = LSTM(32, return_sequences=False, kernel_regularizer=kernel_reg)(combined)
        lstm_final = Dropout(0.3)(lstm_final)
        
        # Output layers
        dense_out = Dense(32, activation='relu', kernel_regularizer=kernel_reg)(lstm_final)
        dense_out = Dropout(0.2)(dense_out)
        outputs = Dense(1, activation='sigmoid')(dense_out)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
        return model
    
    def train_models(self):
        """Train all ML models on both X (selected) and X_full (all features)."""
        print("\n" + "=" * 80)
        print("🤖 STEP 5: TRAINING ALL MODELS (X and X_Full)")
        print("=" * 80)
        print(f"   Available: XGBoost={HAS_XGBOOST}, LightGBM={HAS_LIGHTGBM}, CatBoost={HAS_CATBOOST}, TensorFlow={HAS_TENSORFLOW}")
        
        # Initialize models dictionary (flat structure with model_name -> model_info)
        models = {}

        # Helper: forward evaluation (runs right after training)
        # We evaluate on forward data right away so we can rank models by forward accuracy.
        def eval_forward(model, feature_set, model_type, model_name):
            if feature_set == 'X':
                X_fwd = self.X_forward
            else:
                X_fwd = self.X_full_forward

            if model_type == 'keras':
                # Reshape for recurrent models only (CNN removed)
                if 'LSTM' in model_name or 'GRU' in model_name or 'Attention' in model_name:
                    # LSTM/GRU/Attention expect 3D input: (samples, timesteps, features)
                    X_fwd = self.ensure_numpy(X_fwd).reshape((X_fwd.shape[0], X_fwd.shape[1], 1))
                y_pred = (model.predict(X_fwd, verbose=0) > 0.5).astype(int).flatten()
            else:
                y_pred = model.predict(X_fwd)

            fwd_acc = accuracy_score(self.y_forward, y_pred)
            return float(fwd_acc), y_pred.tolist()

        # Helper function to train and evaluate (test + forward)
        # Centralizes: fit -> test accuracy -> forward accuracy -> store params/results
        def train_eval(name, model, X_tr, X_te, y_tr, y_te, feature_set):
            full_name = f"{name}_{feature_set}"
            try:
                model.fit(X_tr, y_tr)
                acc = accuracy_score(y_te, model.predict(X_te))
                fwd_acc, fwd_pred = eval_forward(model, feature_set, 'sklearn', full_name)
                models[full_name] = {'model': model, 'feature_set': feature_set, 'type': 'sklearn'}
                self.results[full_name] = {
                    'accuracy': float(acc),
                    'forward_accuracy': float(fwd_acc),
                    'predictions': fwd_pred,
                    'feature_set': feature_set,
                    'type': 'sklearn',
                    'params': model.get_params() if hasattr(model, 'get_params') else {}
                }
                print(f"   {full_name}: Test={acc:.4f} | Forward={fwd_acc:.4f}")
                return acc
            except Exception as e:
                print(f"   {full_name} Error: {str(e)}")
                return None
        
        # Helper function for training boosting models with early stopping
        def train_eval_with_early_stopping(name, model, X_tr, X_te, y_tr, y_te, feature_set, model_lib='xgboost'):
            """Train boosting models with early stopping to prevent overfitting."""
            full_name = f"{name}_{feature_set}"
            try:
                # Create validation split from training data (last 10%)
                val_size = int(len(X_tr) * 0.1)
                X_train_es = X_tr[:-val_size] if val_size > 0 else X_tr
                X_val_es = X_tr[-val_size:] if val_size > 0 else X_te
                y_train_es = y_tr.iloc[:-val_size] if val_size > 0 else y_tr
                y_val_es = y_tr.iloc[-val_size:] if val_size > 0 else y_te
                
                early_stopping_rounds = self.config.get('early_stopping_rounds', 50)
                
                if model_lib == 'xgboost':
                    model.fit(
                        X_train_es, y_train_es,
                        eval_set=[(X_val_es, y_val_es)],
                        verbose=False
                    )
                    # Set early_stopping_rounds via set_params for XGBoost
                    model.set_params(early_stopping_rounds=early_stopping_rounds)
                    model.fit(
                        X_train_es, y_train_es,
                        eval_set=[(X_val_es, y_val_es)],
                        verbose=False
                    )
                elif model_lib == 'lightgbm':
                    from lightgbm import early_stopping, log_evaluation
                    model.fit(
                        X_train_es, y_train_es,
                        eval_set=[(X_val_es, y_val_es)],
                        callbacks=[early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
                                   log_evaluation(period=0)]
                    )
                elif model_lib == 'catboost':
                    model.fit(
                        X_train_es, y_train_es,
                        eval_set=(X_val_es, y_val_es),
                        early_stopping_rounds=early_stopping_rounds,
                        verbose=False
                    )
                else:
                    model.fit(X_tr, y_tr)
                
                acc = accuracy_score(y_te, model.predict(X_te))
                fwd_acc, fwd_pred = eval_forward(model, feature_set, 'sklearn', full_name)
                models[full_name] = {'model': model, 'feature_set': feature_set, 'type': 'sklearn'}
                self.results[full_name] = {
                    'accuracy': float(acc),
                    'forward_accuracy': float(fwd_acc),
                    'predictions': fwd_pred,
                    'feature_set': feature_set,
                    'type': 'sklearn',
                    'params': model.get_params() if hasattr(model, 'get_params') else {}
                }
                # Report best iteration if available
                best_iter = getattr(model, 'best_iteration_', getattr(model, 'best_iteration', None))
                if best_iter:
                    print(f"   {full_name}: Test={acc:.4f} | Forward={fwd_acc:.4f} (stopped at iteration {best_iter})")
                else:
                    print(f"   {full_name}: Test={acc:.4f} | Forward={fwd_acc:.4f}")
                return acc
            except Exception as e:
                print(f"   {full_name} Error: {str(e)}")
                return None
        
        # ============================================================
        # CATEGORY 1: SIMPLE ML MODELS
        # ============================================================
        print("\n" + "-" * 60)
        print("📊 CATEGORY 1: SIMPLE ML MODELS")
        print("-" * 60)
        
        # --- Logistic Regression ---
        # Linear baseline; often strong when features are well-engineered.
        print("\n📈 Training Logistic Regression...")
        # ElasticNet penalty uses both L1 and L2 simultaneously:
        # - l1_ratio=0.0 => pure L2
        # - l1_ratio=1.0 => pure L1
        # - 0<l1_ratio<1 => mix of L1 and L2
        lr_params = {
            'random_state': self.config['random_state'],
            'max_iter': 2000,
            'solver': 'saga',
            'penalty': 'elasticnet',
            'l1_ratio': float(self.config.get('lr_l1_ratio', 0.5)),
            'C': float(self.config.get('lr_C', 1.0)),
            'n_jobs': -1,  # Use all CPU cores
        }
        train_eval('LogisticRegression_ElasticNet', LogisticRegression(**lr_params), self.X_train, self.X_test, self.y_train, self.y_test, 'X')
        train_eval('LogisticRegression_ElasticNet', LogisticRegression(**lr_params), self.X_full_train, self.X_full_test, self.y_train, self.y_test, 'Full')
        
        # --- SVM (Linear) ---
        # LinearSVC is much faster than RBF SVC on large datasets (O(n) vs O(n²)).
        # Using dual=False when n_samples > n_features for better performance.
        print("\n🛡️  Training LinearSVC...")
        svm_params = {
            'random_state': self.config['random_state'],
            'C': float(self.config.get('svm_C', 1.0)),
            'penalty': 'l2',  # L2 regularization (default); use 'l1' for sparsity
            'dual': False,  # Faster when n_samples > n_features
            'max_iter': 2000,  # Increase if convergence warnings appear
        }
        train_eval('LinearSVC', LinearSVC(**svm_params), self.X_train, self.X_test, self.y_train, self.y_test, 'X')
        train_eval('LinearSVC', LinearSVC(**svm_params), self.X_full_train, self.X_full_test, self.y_train, self.y_test, 'Full')
        
        # --- KNN ---
        # KNN is a simple non-parametric baseline.
        print("\n🔍 Training KNN...")
        knn_params = {'n_neighbors': 5, 'n_jobs': -1}  # Use all CPU cores
        train_eval('KNN', KNeighborsClassifier(**knn_params), self.X_train, self.X_test, self.y_train, self.y_test, 'X')
        train_eval('KNN', KNeighborsClassifier(**knn_params), self.X_full_train, self.X_full_test, self.y_train, self.y_test, 'Full')
        
        # ============================================================
        # CATEGORY 2: TREE-BASED MODELS
        # ============================================================
        print("\n" + "-" * 60)
        print("🌲 CATEGORY 2: TREE-BASED MODELS")
        print("-" * 60)
        
        # --- Random Forest ---
        # Ensemble of decision trees; robust to non-linearities.
        print("\n🌲 Training Random Forest...")
        rf_params = {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': self.config['random_state'],
            'n_jobs': -1
        }
        train_eval('RandomForest', RandomForestClassifier(**rf_params), self.X_train, self.X_test, self.y_train, self.y_test, 'X')
        train_eval('RandomForest', RandomForestClassifier(**rf_params), self.X_full_train, self.X_full_test, self.y_train, self.y_test, 'Full')
        
        # --- AdaBoost ---
        # Boosting can improve weaker base learners.
        print("\n⚡ Training AdaBoost...")
        ada_params = {'n_estimators': 100, 'random_state': self.config['random_state']}
        train_eval('AdaBoost', AdaBoostClassifier(**ada_params), self.X_train, self.X_test, self.y_train, self.y_test, 'X')
        train_eval('AdaBoost', AdaBoostClassifier(**ada_params), self.X_full_train, self.X_full_test, self.y_train, self.y_test, 'Full')
        
        # --- XGBoost ---
        # Optional advanced gradient boosting model with early stopping.
        if HAS_XGBOOST:
            print("\n🚀 Training XGBoost (with early stopping)...")
            xgb_params = {
                'n_estimators': 500,  # Higher ceiling, early stopping will find optimal
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': self.config['random_state'],
                'use_label_encoder': False,
                'eval_metric': 'logloss',
                'verbosity': 0,
                'reg_alpha': float(self.config.get('xgb_reg_alpha', 0.1)),
                'reg_lambda': float(self.config.get('xgb_reg_lambda', 1.0)),
                'n_jobs': -1,
            }
            train_eval_with_early_stopping('XGBoost', XGBClassifier(**xgb_params), self.X_train, self.X_test, self.y_train, self.y_test, 'X', 'xgboost')
            train_eval_with_early_stopping('XGBoost', XGBClassifier(**xgb_params), self.X_full_train, self.X_full_test, self.y_train, self.y_test, 'Full', 'xgboost')
        
        # --- LightGBM ---
        # Optional fast gradient boosting model with early stopping.
        if HAS_LIGHTGBM:
            print("\n💡 Training LightGBM (with early stopping)...")
            lgbm_params = {
                'n_estimators': 500,  # Higher ceiling, early stopping will find optimal
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': self.config['random_state'],
                'verbose': -1,
                'reg_alpha': float(self.config.get('lgbm_reg_alpha', 0.1)),
                'reg_lambda': float(self.config.get('lgbm_reg_lambda', 1.0)),
                'n_jobs': -1,
            }
            train_eval_with_early_stopping('LightGBM', LGBMClassifier(**lgbm_params), self.X_train, self.X_test, self.y_train, self.y_test, 'X', 'lightgbm')
            train_eval_with_early_stopping('LightGBM', LGBMClassifier(**lgbm_params), self.X_full_train, self.X_full_test, self.y_train, self.y_test, 'Full', 'lightgbm')
        
        # --- CatBoost ---
        # Optional gradient boosting model with early stopping.
        if HAS_CATBOOST:
            print("\n🐱 Training CatBoost (with early stopping)...")
            cat_params = {
                'iterations': 500,  # Higher ceiling, early stopping will find optimal
                'depth': 6,
                'learning_rate': 0.1,
                'random_state': self.config['random_state'],
                'verbose': 0,
                'l2_leaf_reg': float(self.config.get('xgb_reg_lambda', 1.0)),
                'thread_count': -1,
            }
            train_eval_with_early_stopping('CatBoost', CatBoostClassifier(**cat_params), self.X_train, self.X_test, self.y_train, self.y_test, 'X', 'catboost')
            train_eval_with_early_stopping('CatBoost', CatBoostClassifier(**cat_params), self.X_full_train, self.X_full_test, self.y_train, self.y_test, 'Full', 'catboost')
        
        # Print intermediate results
        print("\n" + "=" * 60)
        print("📊 SIMPLE ML & TREE-BASED MODELS SUMMARY")
        print("=" * 60)
        sorted_results = sorted(self.results.items(), key=lambda x: x[1].get('forward_accuracy', 0), reverse=True)
        for i, (name, res) in enumerate(sorted_results, 1):
            print(
                f"  {i:2d}. {name:<25} {res['feature_set']:<10} "
                f"Test: {res['accuracy']:.4f}  Forward: {res.get('forward_accuracy', 0):.4f}"
            )
        
        # ============================================================
        # CATEGORY 3: DNN MODELS (Ask user before training)
        # ============================================================
        print("\n" + "-" * 60)
        print("🧠 CATEGORY 3: DEEP NEURAL NETWORK (DNN) MODELS")
        print("-" * 60)
        
        if not HAS_TENSORFLOW:
            print("⚠️  TensorFlow not available. Skipping DNN models.")
        else:
            print("\nDNN models available:")
            print("   • MLP (Multi-Layer Perceptron)")
            print("   • NN (Neural Network with Dense layers)")
            print("   • Lion (Deep NN)")
            print("   • LSTM (Long Short-Term Memory) - Sequence prediction")
            print("   • GRU (Gated Recurrent Unit) - Sequence prediction")
            print("   • LSTM+Attention - Sequence prediction with attention mechanism")
            print("\nThese models require more training time.")

            train_dnn = input("\n❓ Do you want to train DNN models? (y/n) [default: n]: ").strip().lower()
            if train_dnn in ['y', 'yes', '1']:
                print("\n✅ Training DNN models...")
                early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
                
                # --- MLP ---
                print("\n🧠 Training MLP...")
                mlp_params = {'hidden_layer_sizes': (128, 64, 32), 'random_state': self.config['random_state'], 'max_iter': 500, 'early_stopping': True}
                train_eval('MLP', MLPClassifier(**mlp_params), self.X_train, self.X_test, self.y_train, self.y_test, 'X')
                train_eval('MLP', MLPClassifier(**mlp_params), self.X_full_train, self.X_full_test, self.y_train, self.y_test, 'Full')
                
                # --- NN (Neural Network) ---
                print("\n🔷 Training Neural Network (NN)...")
                # NN on X
                try:
                    # Build + train the NN. validation_split uses the tail of training data for validation.
                    nn_X = self._build_nn_model(self.X_train.shape[1])
                    nn_X.fit(self.X_train, self.y_train, validation_split=0.1, epochs=100, batch_size=32, verbose=0, callbacks=[early_stop])
                    acc_nn_X = accuracy_score(self.y_test, (nn_X.predict(self.X_test, verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_nn_X, fwd_pred_nn_X = eval_forward(nn_X, 'X', 'keras', 'NN_X')
                    models['NN_X'] = {'model': nn_X, 'feature_set': 'X', 'type': 'keras'}
                    self.results['NN_X'] = {'accuracy': float(acc_nn_X), 'forward_accuracy': fwd_acc_nn_X, 'predictions': fwd_pred_nn_X, 'feature_set': 'X', 'params': {}}
                    print(f"   NN_X: Test={acc_nn_X:.4f} | Forward={fwd_acc_nn_X:.4f}")
                except Exception as e:
                    print(f"   NN_X Error: {str(e)}")
                
                # NN on Full
                try:
                    nn_Full = self._build_nn_model(self.X_full_train.shape[1])
                    nn_Full.fit(self.X_full_train, self.y_train, validation_split=0.1, epochs=100, batch_size=32, verbose=0, callbacks=[early_stop])
                    acc_nn_Full = accuracy_score(self.y_test, (nn_Full.predict(self.X_full_test, verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_nn_Full, fwd_pred_nn_Full = eval_forward(nn_Full, 'Full', 'keras', 'NN_Full')
                    models['NN_Full'] = {'model': nn_Full, 'feature_set': 'Full', 'type': 'keras'}
                    self.results['NN_Full'] = {'accuracy': float(acc_nn_Full), 'forward_accuracy': fwd_acc_nn_Full, 'predictions': fwd_pred_nn_Full, 'feature_set': 'Full', 'params': {}}
                    print(f"   NN_Full: Test={acc_nn_Full:.4f} | Forward={fwd_acc_nn_Full:.4f}")
                except Exception as e:
                    print(f"   NN_Full Error: {str(e)}")
                
                # --- LION (Deep NN) ---
                print("\n🦁 Training Lion (Deep NN)...")
                early_stop_lion = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
                
                # Lion on X
                try:
                    lion_X = self._build_lion_model(self.X_train.shape[1])
                    lion_X.fit(self.X_train.to_numpy(), self.y_train, validation_split=0.1, epochs=150, batch_size=32, verbose=0, callbacks=[early_stop_lion])
                    acc_lion_X = accuracy_score(self.y_test, (lion_X.predict(self.X_test.to_numpy(), verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_lion_X, fwd_pred_lion_X = eval_forward(lion_X, 'X', 'keras', 'Lion_X')
                    models['Lion_X'] = {'model': lion_X, 'feature_set': 'X', 'type': 'keras'}
                    self.results['Lion_X'] = {'accuracy': float(acc_lion_X), 'forward_accuracy': fwd_acc_lion_X, 'predictions': fwd_pred_lion_X, 'feature_set': 'X', 'params': {}}
                    print(f"   Lion_X: Test={acc_lion_X:.4f} | Forward={fwd_acc_lion_X:.4f}")
                except Exception as e:
                    print(f"   Lion_X Error: {str(e)}")
                
                # Lion on Full
                try:
                    lion_Full = self._build_lion_model(self.X_full_train.shape[1])
                    lion_Full.fit(self.X_full_train, self.y_train, validation_split=0.1, epochs=150, batch_size=32, verbose=0, callbacks=[early_stop_lion])
                    acc_lion_Full = accuracy_score(self.y_test, (lion_Full.predict(self.X_full_test, verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_lion_Full, fwd_pred_lion_Full = eval_forward(lion_Full, 'Full', 'keras', 'Lion_Full')
                    models['Lion_Full'] = {'model': lion_Full, 'feature_set': 'Full', 'type': 'keras'}
                    self.results['Lion_Full'] = {'accuracy': float(acc_lion_Full), 'forward_accuracy': fwd_acc_lion_Full, 'predictions': fwd_pred_lion_Full, 'feature_set': 'Full', 'params': {}}
                    print(f"   Lion_Full: Test={acc_lion_Full:.4f} | Forward={fwd_acc_lion_Full:.4f}")
                except Exception as e:
                    print(f"   Lion_Full Error: {str(e)}")
                
                # ============================================================
                # LSTM AND GRU MODELS - Specialized for Sequence Prediction
                # ============================================================
                print("\n" + "-" * 60)
                print("🔄 RECURRENT MODELS (LSTM/GRU) - Sequence Prediction")
                print("-" * 60)
                print("   These models are specifically designed for time series data")
                print("   and can learn temporal dependencies in the feature sequences.")
                
                # Reshape data for LSTM/GRU: (samples, timesteps, features)
                # Here we treat each feature as a timestep with 1 feature dimension
                # Convert DataFrames to NumPy arrays before reshaping
                X_train_seq = self.ensure_numpy(self.X_train).reshape((self.X_train.shape[0], self.X_train.shape[1], 1))
                X_test_seq = self.ensure_numpy(self.X_test).reshape((self.X_test.shape[0], self.X_test.shape[1], 1))
                X_full_train_seq = self.ensure_numpy(self.X_full_train).reshape((self.X_full_train.shape[0], self.X_full_train.shape[1], 1))
                X_full_test_seq = self.ensure_numpy(self.X_full_test).reshape((self.X_full_test.shape[0], self.X_full_test.shape[1], 1))
                early_stop_rnn = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
                
                # --- LSTM ---
                print("\n🔁 Training LSTM (Long Short-Term Memory)...")
                # LSTM on X
                try:
                    lstm_X = self._build_lstm_model((self.X_train.shape[1], 1))
                    lstm_X.fit(X_train_seq, self.y_train, validation_split=0.1, epochs=100, batch_size=32, verbose=0, callbacks=[early_stop_rnn])
                    acc_lstm_X = accuracy_score(self.y_test, (lstm_X.predict(X_test_seq, verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_lstm_X, fwd_pred_lstm_X = eval_forward(lstm_X, 'X', 'keras', 'LSTM_X')
                    models['LSTM_X'] = {'model': lstm_X, 'feature_set': 'X', 'type': 'keras'}
                    self.results['LSTM_X'] = {'accuracy': float(acc_lstm_X), 'forward_accuracy': fwd_acc_lstm_X, 'predictions': fwd_pred_lstm_X, 'feature_set': 'X', 'params': {}}
                    print(f"   LSTM_X: Test={acc_lstm_X:.4f} | Forward={fwd_acc_lstm_X:.4f}")
                except Exception as e:
                    print(f"   LSTM_X Error: {str(e)}")
                
                # LSTM on Full
                try:
                    lstm_Full = self._build_lstm_model((self.X_full_train.shape[1], 1))
                    lstm_Full.fit(X_full_train_seq, self.y_train, validation_split=0.1, epochs=100, batch_size=32, verbose=0, callbacks=[early_stop_rnn])
                    acc_lstm_Full = accuracy_score(self.y_test, (lstm_Full.predict(X_full_test_seq, verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_lstm_Full, fwd_pred_lstm_Full = eval_forward(lstm_Full, 'Full', 'keras', 'LSTM_Full')
                    models['LSTM_Full'] = {'model': lstm_Full, 'feature_set': 'Full', 'type': 'keras'}
                    self.results['LSTM_Full'] = {'accuracy': float(acc_lstm_Full), 'forward_accuracy': fwd_acc_lstm_Full, 'predictions': fwd_pred_lstm_Full, 'feature_set': 'Full', 'params': {}}
                    print(f"   LSTM_Full: Test={acc_lstm_Full:.4f} | Forward={fwd_acc_lstm_Full:.4f}")
                except Exception as e:
                    print(f"   LSTM_Full Error: {str(e)}")
                
                # --- GRU ---
                print("\n🔃 Training GRU (Gated Recurrent Unit)...")
                # GRU on X
                try:
                    gru_X = self._build_gru_model((self.X_train.shape[1], 1))
                    gru_X.fit(X_train_seq, self.y_train, validation_split=0.1, epochs=100, batch_size=32, verbose=0, callbacks=[early_stop_rnn])
                    acc_gru_X = accuracy_score(self.y_test, (gru_X.predict(X_test_seq, verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_gru_X, fwd_pred_gru_X = eval_forward(gru_X, 'X', 'keras', 'GRU_X')
                    models['GRU_X'] = {'model': gru_X, 'feature_set': 'X', 'type': 'keras'}
                    self.results['GRU_X'] = {'accuracy': float(acc_gru_X), 'forward_accuracy': fwd_acc_gru_X, 'predictions': fwd_pred_gru_X, 'feature_set': 'X', 'params': {}}
                    print(f"   GRU_X: Test={acc_gru_X:.4f} | Forward={fwd_acc_gru_X:.4f}")
                except Exception as e:
                    print(f"   GRU_X Error: {str(e)}")
                
                # GRU on Full
                try:
                    gru_Full = self._build_gru_model((self.X_full_train.shape[1], 1))
                    gru_Full.fit(X_full_train_seq, self.y_train, validation_split=0.1, epochs=100, batch_size=32, verbose=0, callbacks=[early_stop_rnn])
                    acc_gru_Full = accuracy_score(self.y_test, (gru_Full.predict(X_full_test_seq, verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_gru_Full, fwd_pred_gru_Full = eval_forward(gru_Full, 'Full', 'keras', 'GRU_Full')
                    models['GRU_Full'] = {'model': gru_Full, 'feature_set': 'Full', 'type': 'keras'}
                    self.results['GRU_Full'] = {'accuracy': float(acc_gru_Full), 'forward_accuracy': fwd_acc_gru_Full, 'predictions': fwd_pred_gru_Full, 'feature_set': 'Full', 'params': {}}
                    print(f"   GRU_Full: Test={acc_gru_Full:.4f} | Forward={fwd_acc_gru_Full:.4f}")
                except Exception as e:
                    print(f"   GRU_Full Error: {str(e)}")
                
                # --- LSTM with Attention ---
                print("\n🎯 Training LSTM with Attention Mechanism...")
                # LSTM+Attention on X
                try:
                    lstm_att_X = self._build_lstm_attention_model((self.X_train.shape[1], 1))
                    lstm_att_X.fit(X_train_seq, self.y_train, validation_split=0.1, epochs=100, batch_size=32, verbose=0, callbacks=[early_stop_rnn])
                    acc_lstm_att_X = accuracy_score(self.y_test, (lstm_att_X.predict(X_test_seq, verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_lstm_att_X, fwd_pred_lstm_att_X = eval_forward(lstm_att_X, 'X', 'keras', 'LSTM_Attention_X')
                    models['LSTM_Attention_X'] = {'model': lstm_att_X, 'feature_set': 'X', 'type': 'keras'}
                    self.results['LSTM_Attention_X'] = {'accuracy': float(acc_lstm_att_X), 'forward_accuracy': fwd_acc_lstm_att_X, 'predictions': fwd_pred_lstm_att_X, 'feature_set': 'X', 'params': {}}
                    print(f"   LSTM_Attention_X: Test={acc_lstm_att_X:.4f} | Forward={fwd_acc_lstm_att_X:.4f}")
                except Exception as e:
                    print(f"   LSTM_Attention_X Error: {str(e)}")
                
                # LSTM+Attention on Full
                try:
                    lstm_att_Full = self._build_lstm_attention_model((self.X_full_train.shape[1], 1))
                    lstm_att_Full.fit(X_full_train_seq, self.y_train, validation_split=0.1, epochs=100, batch_size=32, verbose=0, callbacks=[early_stop_rnn])
                    acc_lstm_att_Full = accuracy_score(self.y_test, (lstm_att_Full.predict(X_full_test_seq, verbose=0) > 0.5).astype(int).flatten())
                    fwd_acc_lstm_att_Full, fwd_pred_lstm_att_Full = eval_forward(lstm_att_Full, 'Full', 'keras', 'LSTM_Attention_Full')
                    models['LSTM_Attention_Full'] = {'model': lstm_att_Full, 'feature_set': 'Full', 'type': 'keras'}
                    self.results['LSTM_Attention_Full'] = {'accuracy': float(acc_lstm_att_Full), 'forward_accuracy': fwd_acc_lstm_att_Full, 'predictions': fwd_pred_lstm_att_Full, 'feature_set': 'Full', 'params': {}}
                    print(f"   LSTM_Attention_Full: Test={acc_lstm_att_Full:.4f} | Forward={fwd_acc_lstm_att_Full:.4f}")
                except Exception as e:
                    print(f"   LSTM_Attention_Full Error: {str(e)}")
                
            else:
                print("\n⏭️  Skipping DNN models.")
        
        self.models = models
        results=self.results
        
        # Print final summary (all models ranked by forward accuracy)
        print("\n" + "=" * 80)
        print("📊 FINAL TRAINING SUMMARY")
        print("=" * 80)
        sorted_results = sorted(
            [(name, res) for name, res in self.results.items()],
            key=lambda x: x[1].get('forward_accuracy', 0),
            reverse=True
        )
        for i, (name, res) in enumerate(sorted_results, 1):
            print(
                f"  {i:2d}. {name:<25} {res.get('feature_set', 'unknown'):<10} "
                f"Test: {res['accuracy']:.4f}  Forward: {res.get('forward_accuracy', 0):.4f}"
            )
        
        return True
    
    def evaluate_models(self):
        """Évalue les modèles sur les données de forward test."""
        print("\n" + "=" * 80)
        print("📊 ÉTAPE 6: ÉVALUATION FORWARD TEST")
        print("=" * 80)
        
        if not self.models:
            print("❌ Aucun modèle à évaluer.")
            return False

        for name, model_info in self.models.items():
            # Correction du KeyError: 'model' en s'assurant que model_info est bien le dict attendu
            if not isinstance(model_info, dict) or 'model' not in model_info:
                continue
                
            try:
                model = model_info['model']
                feature_set = model_info['feature_set']
                model_type = model_info.get('type', 'sklearn')
                
                X_fwd = self.X_forward if feature_set == 'X' else self.X_full_forward
                X_fwd_np = self.ensure_numpy(X_fwd)
                
                # Éviter de recalculer si déjà fait
                if name in self.results and self.results[name].get('forward_accuracy', 0) > 0:
                    continue

                if model_type == 'keras':
                    if any(k in name for k in ['LSTM', 'GRU', 'Attention']):
                        X_input = X_fwd_np.reshape((X_fwd_np.shape[0], X_fwd_np.shape[1], 1))
                    else:
                        X_input = X_fwd_np
                    y_pred = (model.predict(X_input, verbose=0) > 0.5).astype(int).flatten()
                else:
                    y_pred = model.predict(X_fwd_np)
                
                accuracy = accuracy_score(self.y_forward, y_pred)
                
                if name not in self.results:
                    self.results[name] = {'accuracy': 0, 'feature_set': feature_set}
                
                self.results[name]['forward_accuracy'] = float(accuracy)
                self.results[name]['predictions'] = y_pred.tolist()
                
            except Exception as e:
                print(f"   Erreur d'évaluation {name}: {str(e)}")
        
        # Sélection du meilleur modèle
        if self.results:
            self.best_model_name = max(self.results, key=lambda k: self.results[k].get('forward_accuracy', 0))
            self.best_model = self.models.get(self.best_model_name)
            print(f"\n🏆 Meilleur Modèle: {self.best_model_name}")
        
        return True
    
    def save_results(self):
        """Save all results to files."""
        print("\n" + "=" * 80)
        print("💾 STEP 7: SAVING RESULTS")
        print("=" * 80)

        def _series_to_floats(series):
            """Convert a pandas Series to a JSON-friendly float dict."""
            if series is None:
                return None
            try:
                return {k: float(v) for k, v in series.items()}
            except Exception:
                return None
        
        # Save configuration
        # config.json captures what data/timeframe/parameters were used for reproducibility.
        config_path = self.output_dir / "config.json"
        scaler_mean = _series_to_floats(self.scaler['mean']) if hasattr(self, 'scaler') and self.scaler else None
        scaler_std = _series_to_floats(self.scaler['std']) if hasattr(self, 'scaler') and self.scaler else None
        scaler_full_mean = _series_to_floats(self.scaler_full['mean']) if hasattr(self, 'scaler_full') and self.scaler_full else None
        scaler_full_std = _series_to_floats(self.scaler_full['std']) if hasattr(self, 'scaler_full') and self.scaler_full else None
        config_data = {
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'data_source': 'CSV only (yfinance excluded)',
            'csv_path': self.csv_base_path.format(timeframe=self.timeframe),
            'parameters': self.config,
            'timestamp': datetime.now().isoformat(),
            'total_models_trained': len(self.models),
            'scaler': {
                'X_mean': scaler_mean,
                'X_std': scaler_std,
                'X_full_mean': scaler_full_mean,
                'X_full_std': scaler_full_std,
            }
        }
        with open(config_path, 'w') as f:
            json.dump(config_data, f, indent=2)
        print(f"✅ Configuration saved: {config_path}")
        
        # Save model parameters
        # model_parameters.json stores hyperparameters and metrics for each trained model.
        params_path = self.output_dir / "model_parameters.json"
        params_data = {}
        for name, result in self.results.items():
            model_info = self.models.get(name, {})
            model_obj = model_info.get('model', None)
            model_type = model_info.get('type', result.get('type', 'sklearn'))
            params_data[name] = {
                'accuracy': result['accuracy'],
                'forward_accuracy': result.get('forward_accuracy', 0),
                'feature_set': result.get('feature_set', 'unknown'),
                'type': model_type,
                'model_class': type(model_obj).__name__ if model_obj is not None else None,
                'parameters': {k: str(v) for k, v in result.get('params', {}).items()}
            }
        with open(params_path, 'w') as f:
            json.dump(params_data, f, indent=2)
        print(f"✅ Model parameters saved: {params_path}")

        # Save full, structured model registry (easy to query later)
        # This file is designed for downstream extraction/analysis.
        def _jsonify(value):
            """Convert common ML objects into JSON-serializable forms."""
            try:
                import numpy as _np
                if isinstance(value, (_np.integer,)):
                    return int(value)
                if isinstance(value, (_np.floating,)):
                    return float(value)
                if isinstance(value, (_np.bool_,)):
                    return bool(value)
            except Exception:
                pass

            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            if isinstance(value, (list, tuple)):
                return [_jsonify(v) for v in value]
            if isinstance(value, dict):
                return {str(k): _jsonify(v) for k, v in value.items()}
            return str(value)

        sorted_models = sorted(self.results.items(), key=lambda x: x[1].get('forward_accuracy', 0), reverse=True)
        leaderboard = []
        registry_models = {}
        for rank, (name, res) in enumerate(sorted_models, start=1):
            model_info = self.models.get(name, {})
            model_obj = model_info.get('model', None)
            model_type = model_info.get('type', res.get('type', 'sklearn'))

            entry = {
                'name': name,
                'rank_forward': rank,
                'type': model_type,
                'model_class': type(model_obj).__name__ if model_obj is not None else None,
                'feature_set': res.get('feature_set', model_info.get('feature_set', 'unknown')),
                'metrics': {
                    'test_accuracy': float(res.get('accuracy', 0)),
                    'forward_accuracy': float(res.get('forward_accuracy', 0)),
                },
                'hyperparameters': _jsonify(res.get('params', {})),
            }

            # Optional: store lightweight Keras architecture info
            if model_type == 'keras' and model_obj is not None:
                try:
                    entry['keras'] = {
                        'input_shape': getattr(model_obj, 'input_shape', None),
                        'output_shape': getattr(model_obj, 'output_shape', None),
                        'num_params': int(model_obj.count_params()) if hasattr(model_obj, 'count_params') else None,
                        'model_json': model_obj.to_json() if hasattr(model_obj, 'to_json') else None,
                    }
                except Exception:
                    entry['keras'] = {
                        'input_shape': getattr(model_obj, 'input_shape', None),
                        'output_shape': getattr(model_obj, 'output_shape', None),
                    }

            registry_models[name] = entry
            leaderboard.append({
                'rank': rank,
                'model': name,
                'type': entry['type'],
                'feature_set': entry['feature_set'],
                'test_acc': entry['metrics']['test_accuracy'],
                'forward_acc': entry['metrics']['forward_accuracy'],
            })

        registry_path = self.output_dir / 'models_registry.json'
        registry_data = {
            'schema_version': 1,
            'created_at': datetime.now().isoformat(),
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'best_model': self.best_model_name,
            'total_models': len(self.models),
            'leaderboard_forward': leaderboard,
            'models': registry_models,
        }
        with open(registry_path, 'w') as f:
            json.dump(registry_data, f, indent=2)
        print(f"✅ Models registry saved: {registry_path}")
        
        # Save results summary with ranking
        # results_summary.json is a quick dashboard: ranking + best model chosen.
        summary_path = self.output_dir / "results_summary.json"
        sorted_models = sorted(self.results.items(), key=lambda x: x[1].get('forward_accuracy', 0), reverse=True)
        summary_data = {
            'best_model': self.best_model_name,
            'best_model_train_accuracy': self.results[self.best_model_name]['accuracy'],
            'best_model_forward_accuracy': self.results[self.best_model_name].get('forward_accuracy', 0),
            'ranking': [{'rank': i+1, 'model': name, 'feature_set': res.get('feature_set', 'unknown'),
                        'train_acc': res['accuracy'], 'forward_acc': res.get('forward_accuracy', 0)} 
                       for i, (name, res) in enumerate(sorted_models)],
            'all_models': {k: {'accuracy': v['accuracy'], 'forward_accuracy': v.get('forward_accuracy', 0), 
                              'feature_set': v.get('feature_set', 'unknown')} 
                          for k, v in self.results.items()}
        }
        with open(summary_path, 'w') as f:
            json.dump(summary_data, f, indent=2)
        print(f"✅ Results summary saved: {summary_path}")
        
        # ============================================================
        # Save ALL trained models (not just the best one)
        # ============================================================
        print("\n💾 Saving ALL trained models...")
        models_dir = self.output_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        
        saved_models_count = 0
        failed_models = []
        
        for model_name, model_info in self.models.items():
            try:
                model_obj = model_info.get('model')
                model_type = model_info.get('type', 'sklearn')
                
                if model_obj is None:
                    failed_models.append((model_name, "No model object"))
                    continue
                
                if model_type == 'keras':
                    # Save Keras model
                    model_path = models_dir / f"{model_name}.keras"
                    model_obj.save(model_path)
                else:
                    # Save sklearn/other model as pickle
                    model_path = models_dir / f"{model_name}.pkl"
                    with open(model_path, 'wb') as f:
                        pickle.dump(model_obj, f)
                
                saved_models_count += 1
            except Exception as e:
                failed_models.append((model_name, str(e)))
        
        print(f"✅ Saved {saved_models_count}/{len(self.models)} models to: {models_dir}")
        if failed_models:
            print(f"⚠️  Failed to save {len(failed_models)} models:")
            for name, error in failed_models:
                print(f"      - {name}: {error}")
        
        # Also save the best model in the root output_dir for backward compatibility
        # (This keeps the old behavior so existing notebooks continue to work)
        model_info = self.best_model
        if model_info.get('type') == 'keras':
            # Save Keras model
            model_path = self.output_dir / "best_model.keras"
            model_info['model'].save(model_path)
            print(f"✅ Best Keras model saved: {model_path}")
        else:
            # Save sklearn model
            model_path = self.output_dir / "best_model.pkl"
            with open(model_path, 'wb') as f:
                pickle.dump(model_info['model'], f)
            print(f"✅ Best model saved: {model_path}")
        
        # Save scaler
        # You need the scaler at inference time to transform live features consistently.
        if hasattr(self, 'scaler') and self.scaler is not None:
            scaler_path = self.output_dir / "scaler.pkl"
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            print(f"✅ Scaler saved: {scaler_path}")
        else:
            print("⚠️  No scaler to save (scaler params are in config.json)")

        # Save scaler for Full feature set (when available)
        # This is required when best model uses the "Full" feature set.
        scaler_full = getattr(self, "scaler_full", None)
        if scaler_full is not None:
            scaler_full_path = self.output_dir / "scaler_full.pkl"
            with open(scaler_full_path, 'wb') as f:
                pickle.dump(scaler_full, f)
            print(f"✅ Full-feature scaler saved: {scaler_full_path}")
        
        # Save mean and std as separate JSON files for easy access
        # Selected features (X)
        if hasattr(self, 'scaler') and self.scaler is not None:
            X_selected_mean = self.scaler['mean'].to_dict() if hasattr(self.scaler['mean'], 'to_dict') else dict(self.scaler['mean'])
            X_selected_std = self.scaler['std'].to_dict() if hasattr(self.scaler['std'], 'to_dict') else dict(self.scaler['std'])
            
            with open(self.output_dir / "X_selected_mean.json", 'w') as f:
                json.dump(X_selected_mean, f, indent=2)
            with open(self.output_dir / "X_selected_std.json", 'w') as f:
                json.dump(X_selected_std, f, indent=2)
            print(f"✅ X_selected_mean.json and X_selected_std.json saved")
        
        # Full features (X_full)
        if scaler_full is not None:
            X_full_mean = scaler_full['mean'].to_dict() if hasattr(scaler_full['mean'], 'to_dict') else dict(scaler_full['mean'])
            X_full_std = scaler_full['std'].to_dict() if hasattr(scaler_full['std'], 'to_dict') else dict(scaler_full['std'])
            
            with open(self.output_dir / "X_full_mean.json", 'w') as f:
                json.dump(X_full_mean, f, indent=2)
            with open(self.output_dir / "X_full_std.json", 'w') as f:
                json.dump(X_full_std, f, indent=2)
            print(f"✅ X_full_mean.json and X_full_std.json saved")
        
        # Save feature columns
        # Feature names are essential for reproducing the exact feature set at inference time.
        features_path = self.output_dir / "features.json"
        features_data = {
            'X_features': self.X_columns if hasattr(self, 'X_columns') else [],
            'X_full_features': self.X_full_columns if hasattr(self, 'X_full_columns') else [],
            'best_model_feature_set': self.best_model.get('feature_set', 'X'),
            'num_X_features': len(self.X_columns) if hasattr(self, 'X_columns') else 0,
            'num_X_full_features': len(self.X_full_columns) if hasattr(self, 'X_full_columns') else 0,
        }
        with open(features_path, 'w') as f:
            json.dump(features_data, f, indent=2)
        print(f"✅ Feature columns saved: {features_path}")
        
        # Save predictions
        # predictions.csv includes forward timestamps, actual labels, predicted labels,
        # and (when available) predicted probabilities.
        predictions_path = self.output_dir / "predictions.csv"
        timestamps = self.y_forward.index
        predictions_df = pd.DataFrame({
            'datetime': timestamps,
            'actual': self.y_forward.values,
            'predicted': self.results[self.best_model_name]['predictions']
        })

        # Add probability column when available for the best model
        # Not all sklearn estimators implement predict_proba. For those, prob_up is omitted.
        try:
            model_info = self.best_model
            model = model_info['model']
            feature_set = model_info.get('feature_set', 'X')
            model_type = model_info.get('type', 'sklearn')
            X_fwd = self.X_forward if feature_set == 'X' else self.X_full_forward

            X_fwd_np = self.ensure_numpy(X_fwd)
            if model_type == 'keras':
                X_in = X_fwd_np
                probs_all = model.predict(X_in, verbose=0).astype(float).flatten()
                predictions_df['prob_up'] = probs_all
            else:
                if hasattr(model, 'predict_proba'):
                    probs_all = model.predict_proba(X_fwd_np)[:, 1].astype(float)
                    predictions_df['prob_up'] = probs_all
        except Exception:
            pass

        predictions_df.to_csv(predictions_path, index=False)
        print(f"✅ Predictions saved: {predictions_path}")
        
        print(f"\n✅ All results saved to: {self.output_dir}")
        
        return True
    
    def run_pipeline(self):
        """Run the complete pipeline."""
        # Orchestrates the entire workflow in a deterministic order.
        # Any exception is caught and printed (with traceback) for debugging.
        print("\n" + "=" * 80)
        print("🚀 RUNNING COMPLETE PIPELINE")
        print("=" * 80)
        
        try:
            self.create_output_directory()
            self.load_data()
            self.calculate_indicators()
            self.feature_selection()
            self.split_and_scale()
            self.train_models()
            self.evaluate_models()
            self.report_last_forward_predictions(n=3)
            # Extra report: only take forward trades when best model is confident.
            # LONG: prob(up) >= 0.55, SHORT: prob(up) < 0.40
            self.report_high_confidence_forward_trades(long_threshold=0.55, short_threshold=0.40)
            self.save_results()
            
            print("\n" + "=" * 80)
            print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
            print("=" * 80)
            print(f"\n📁 Results saved in: {self.output_dir}")
            print(f"🏆 Best Model: {self.best_model_name}")
            print(f"   Forward Test Accuracy: {self.results[self.best_model_name]['forward_accuracy']:.4f}")
            
            return True
            
        except Exception as e:
            print(f"\n❌ ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main function."""
    # CLI entrypoint that loops until the user chooses Exit.
    pipeline = TradingStrategyPipeline()
    
    while True:
        choice = pipeline.show_menu()
        
        if choice == '1':
            pipeline.select_symbol_and_timeframe()
        elif choice == '2':
            pipeline.configure_parameters(interactive=True)
        elif choice == '3':
            # Runs with defaults if user didn't select anything.
            pipeline.run_pipeline()
        elif choice == '4':
            print("\n👋 Exiting...")
            break
        else:
            print("\n⚠️  Invalid choice. Please try again.")


if __name__ == "__main__":
    # Only run the menu when executed as a script (not when imported as a module).
    main()