# ML Trading Strategy Pipeline - Professional Edition

A sophisticated machine learning pipeline for developing, testing, and deploying trading strategies on cryptocurrency markets. This project features an interactive CLI, advanced feature engineering, multi-model support (including Deep Learning), and rigorous backtesting capabilities.

## 🚀 Features

-   **Interactive CLI**: Easy-to-use menu for selecting symbols and timeframes.
-   **Hybrid Data Source**: 
    -   Uses local CSV data for robust training and testing.
    -   Fetches live data via `yfinance` for forward testing (out-of-sample).
-   **Advanced Feature Engineering**: 
    -   Technical Indicators via `TA-Lib`.
    -   Custom features (volatility, momentum, trends).
-   **Smart Feature Selection**:
    -   Correlation filtering to remove redundant features.
    -   Variance Inflation Factor (VIF) to reduce multicollinearity.
    -   PCA (Principal Component Analysis) for dimensionality reduction.
-   **Multi-Model Architecture**:
    -   Ensemble Methods: Random Forest, AdaBoost, XGBoost, LightGBM, CatBoost.
    -   Deep Learning: TensorFlow/Keras Neural Networks (LSTM, GRU, CNN).
    -   Classical ML: SVM, Logistic Regression, KNN.
-   **Rigorous Validation**:
    -   Sequential Train/Test splits to prevent look-ahead bias.
    -   Z-score normalization using training statistics.
    -   Forward testing on recent live market data.

## 📁 Project Structure

```
├── ETH USDT data/          # Folder containing historical CSV data
│   ├── ETHUSDT_15m.csv
│   ├── ETHUSDT_1h.csv
│   └── ...
├── test.py                 # Main execution script
├── feature_extraction.ipynb # Notebook for feature engineering logic
├── NB_09_MLBacktester.ipynb # Notebook for ML backtesting analysis
├── environment.yml         # Conda environment configuration
└── README.md               # Project documentation
```

## 🛠️ Installation

### Prerequisites

-   Python 3.10 or higher
-   Conda (recommended) or pip

### Setup Environment

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/ml-trading-pipeline.git
    cd ml-trading-pipeline
    ```

2.  Create the Conda environment using the provided `environment.yml`:
    ```bash
    conda env create -f environment.yml
    ```

3.  Activate the environment:
    ```bash
    conda activate trading_env
    ```

## 📊 Usage

1.  **Prepare Data**: Ensure your historical CSV data is in the `ETH USDT data/` folder. The filenames should follow the format `SYMBOL_TIMEFRAME.csv` (e.g., `ETHUSDT_1h.csv`).

2.  **Run the Pipeline**:
    ```bash
    python test.py
    ```

3.  **Follow the Prompts**:
    -   Select the target symbol (e.g., ETH-USD).
    -   Select the timeframe (e.g., 1h, 15m).
    -   The script will automatically:
        -   Load historical CSV data.
        -   Fetch recent data from Yahoo Finance for forward testing.
        -   Engineer features and clean data.
        -   Train multiple models.
        -   Display performance metrics (Accuracy, Precision, Recall, F1-Score).
        -   Save the best models and configuration.

## 🧠 Logic & Workflow

The pipeline follows a strict professional workflow to ensure model robustness:

1.  **Data Ingestion**: Loads historical OHLCV data from CSVs and appends recent live data from `yfinance`.
2.  **Preprocessing**: Handles missing values and aligns timestamps.
3.  **Feature Generation**: Computes a rich set of technical indicators (RSI, MACD, Bollinger Bands, ATR, etc.).
4.  **Feature Selection**: 
    -   Removes highly correlated features (>95% correlation).
    -   Applies PCA to reduce noise and dimensionality.
5.  **Splitting**: 
    -   **Training Set**: Historical data for model learning.
    -   **Test Set**: Recent historical data for validation.
    -   **Forward Set**: Live data (fetched via API) completely unseen during training.
6.  **Normalization**: Standardizes features ($Z = \frac{X - \mu}{\sigma}$) using parameters derived *only* from the training set to avoid data leakage.
7.  **Training**: Trains various classifiers to predict price direction (Up/Down).
8.  **Evaluation**: Compares models based on predictive accuracy and risk metrics.

## 📦 Dependencies

-   `numpy`, `pandas`: Data manipulation.
-   `yfinance`: Live market data.
-   `ta-lib`: Technical analysis library.
-   `scikit-learn`: Standard ML algorithms and preprocessing.
-   `xgboost`, `lightgbm`, `catboost`: Gradient boosting frameworks.
-   `tensorflow`: Deep learning models.
-   `statsmodels`: Statistical tests.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.
