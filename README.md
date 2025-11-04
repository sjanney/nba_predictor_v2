# NBA Ensemble Betting Predictor

A machine learning system that uses an ensemble of smaller AI models (Random Forest, XGBoost, Gradient Boosting, Neural Network) to predict NBA game winners (moneyline bets). The system uses free NBA data sources and displays predictions through a Rich terminal UI showing model votes, confidence scores, and feature importance.

## Features

- **Ensemble Learning**: Combines predictions from 4 different ML models (Random Forest, XGBoost, Gradient Boosting, Neural Network)
- **Rich Terminal UI**: Beautiful, interactive terminal interface with:
  - Game predictions table
  - Individual model votes breakdown
  - Feature importance visualization
  - Color-coded confidence levels
- **Free Data Sources**: Uses free NBA APIs and public datasets
- **Feature Engineering**: Calculates team averages, recent form, home/away splits, head-to-head records, and more

## Installation

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Train Models

First, train the ensemble models on historical data:

```bash
python main.py --train
```

This will:
- Collect historical NBA game data
- Preprocess and engineer features
- Train all 4 models
- Save the trained ensemble model

### 2. View Predictions

Display predictions for upcoming games:

```bash
python main.py
```

### 3. Live Mode

Run with live updates (refreshes every 60 seconds):

```bash
python main.py --live
```

### 4. Predict Specific Days Ahead

Predict games for a specific number of days ahead:

```bash
python main.py --days 3
```

## Project Structure

```
nba_predictor_v2/
├── main.py                 # Main entry point
├── config.py               # Configuration settings
├── predictor.py            # Prediction orchestration
├── requirements.txt        # Python dependencies
├── data/
│   ├── collector.py       # NBA data collection
│   └── preprocessor.py    # Data preprocessing & feature engineering
├── models/
│   ├── ensemble.py        # Ensemble model implementation
│   └── trainer.py         # Model training script
└── ui/
    └── terminal_app.py    # Rich terminal UI
```

## How It Works

1. **Data Collection**: Fetches historical NBA game data from free APIs
2. **Feature Engineering**: Creates features like:
   - Team averages (points, rebounds, assists)
   - Recent form (win percentage in last 5 games)
   - Home/away splits
   - Head-to-head records
   - Rest days
   - Opponent averages
3. **Model Training**: Trains 4 different ML models on historical data
4. **Ensemble Voting**: Combines predictions using soft voting (averages probabilities)
5. **Prediction Display**: Shows predictions with model breakdown and feature importance

## Model Details

- **Random Forest**: 100 trees, max depth 20
- **XGBoost**: 100 estimators, max depth 6, learning rate 0.1
- **Gradient Boosting**: 100 estimators, max depth 5, learning rate 0.1
- **Neural Network**: 2 hidden layers (100, 50 neurons), ReLU activation

## Configuration

Edit `config.py` to customize:
- Model parameters
- Features to use
- Data sources
- UI refresh rate
- Confidence thresholds

## Notes

- The system uses free NBA APIs which may have rate limits
- Sample data is used if APIs are unavailable
- Models are saved to `trained_models/` directory
- For best results, train on at least 100+ games

## License

This project is for educational purposes only. Sports betting may be illegal in your jurisdiction. Please gamble responsibly.
