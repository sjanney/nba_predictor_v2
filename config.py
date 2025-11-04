"""
Configuration file for NBA Betting Predictor
"""

# NBA API Configuration
NBA_API_BASE_URL = "https://stats.nba.com/stats"
NBA_API_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://www.nba.com/"
}

# Model Configuration
MODEL_PARAMS = {
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 20,
        "random_state": 42,
        "n_jobs": -1
    },
    "xgboost": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42
    },
    "gradient_boosting": {
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.1,
        "random_state": 42
    },
    "neural_network": {
        "hidden_layer_sizes": (100, 50),
        "activation": "relu",
        "solver": "adam",
        "max_iter": 500,
        "random_state": 42
    }
}

# Data Configuration
SEASONS_TO_FETCH = ["2022-23", "2023-24", "2024-25"]  # Recent seasons for training
MIN_GAMES_FOR_TRAINING = 100

# Feature Configuration
FEATURES = [
    "home_team_avg_points",
    "away_team_avg_points",
    "home_team_avg_rebounds",
    "away_team_avg_rebounds",
    "home_team_avg_assists",
    "away_team_avg_assists",
    "home_team_win_pct",
    "away_team_win_pct",
    "home_team_recent_form",
    "away_team_recent_form",
    "home_team_home_win_pct",
    "away_team_away_win_pct",
    "head_to_head_home_wins",
    "head_to_head_total_games",
    "home_team_rest_days",
    "away_team_rest_days",
    "home_team_avg_opponent_points",
    "away_team_avg_opponent_points"
]

# UI Configuration
UI_REFRESH_RATE = 60  # seconds
CONFIDENCE_THRESHOLDS = {
    "high": 0.65,
    "medium": 0.55,
    "low": 0.45
}

# File Paths
MODELS_DIR = "models"
DATA_DIR = "data"
TRAINED_MODELS_DIR = "trained_models"

