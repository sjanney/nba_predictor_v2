"""
Data Preprocessor - Cleans and engineers features for NBA game prediction
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
import config


class NBADataPreprocessor:
    """Preprocesses NBA game data for machine learning"""
    
    def __init__(self):
        self.feature_columns = config.FEATURES
        self.scaler = None
    
    def calculate_team_averages(self, games_df: pd.DataFrame, team_id: str, 
                               num_games: int = 10) -> Dict:
        """Calculate team averages over last N games"""
        # Convert team_id to string for comparison
        team_id = str(team_id)
        
        # Ensure GAME_DATE is datetime and sort
        games_df = games_df.copy()
        if 'GAME_DATE' in games_df.columns:
            games_df['GAME_DATE'] = pd.to_datetime(games_df['GAME_DATE'], errors='coerce')
            games_df = games_df.sort_values('GAME_DATE')
        
        team_games = games_df[
            (games_df['HOME_TEAM_ID'].astype(str) == team_id) | 
            (games_df['VISITOR_TEAM_ID'].astype(str) == team_id)
        ].tail(num_games)
        
        if team_games.empty:
            return {
                'points': 100,
                'rebounds': 40,
                'assists': 20,
                'win_pct': 0.5
            }
        
        points = []
        rebounds = []
        assists = []
        wins = 0
        
        for _, game in team_games.iterrows():
            if str(game.get('HOME_TEAM_ID', '')) == team_id:
                points.append(game.get('PTS_home', 100))
                rebounds.append(game.get('REB_home', 40))
                assists.append(game.get('AST_home', 20))
                if game.get('HOME_TEAM_WINS', 0) == 1:
                    wins += 1
            else:
                points.append(game.get('PTS_away', 100))
                rebounds.append(game.get('REB_away', 40))
                assists.append(game.get('AST_away', 20))
                if game.get('HOME_TEAM_WINS', 0) == 0:
                    wins += 1
        
        return {
            'points': np.mean(points) if points else 100,
            'rebounds': np.mean(rebounds) if rebounds else 40,
            'assists': np.mean(assists) if assists else 20,
            'win_pct': wins / len(team_games) if len(team_games) > 0 else 0.5
        }
    
    def calculate_recent_form(self, games_df: pd.DataFrame, team_id: str, 
                             num_games: int = 5) -> float:
        """Calculate win percentage in last N games (recent form)"""
        # Convert team_id to string for comparison
        team_id = str(team_id)
        
        # Ensure GAME_DATE is datetime and sort
        games_df = games_df.copy()
        if 'GAME_DATE' in games_df.columns:
            games_df['GAME_DATE'] = pd.to_datetime(games_df['GAME_DATE'], errors='coerce')
            games_df = games_df.sort_values('GAME_DATE')
        
        team_games = games_df[
            (games_df['HOME_TEAM_ID'].astype(str) == team_id) | 
            (games_df['VISITOR_TEAM_ID'].astype(str) == team_id)
        ].tail(num_games)
        
        if team_games.empty:
            return 0.5
        
        wins = 0
        for _, game in team_games.iterrows():
            if str(game.get('HOME_TEAM_ID', '')) == team_id and game.get('HOME_TEAM_WINS', 0) == 1:
                wins += 1
            elif str(game.get('VISITOR_TEAM_ID', '')) == team_id and game.get('HOME_TEAM_WINS', 0) == 0:
                wins += 1
        
        return wins / len(team_games) if len(team_games) > 0 else 0.5
    
    def calculate_home_away_splits(self, games_df: pd.DataFrame, team_id: str) -> Dict:
        """Calculate home and away win percentages"""
        team_id = str(team_id)
        home_games = games_df[games_df['HOME_TEAM_ID'].astype(str) == team_id]
        away_games = games_df[games_df['VISITOR_TEAM_ID'].astype(str) == team_id]
        
        home_wins = home_games['HOME_TEAM_WINS'].sum() if 'HOME_TEAM_WINS' in home_games.columns else 0
        home_win_pct = home_wins / len(home_games) if len(home_games) > 0 else 0.5
        
        away_wins = (away_games['HOME_TEAM_WINS'] == 0).sum() if 'HOME_TEAM_WINS' in away_games.columns else 0
        away_win_pct = away_wins / len(away_games) if len(away_games) > 0 else 0.5
        
        return {
            'home_win_pct': home_win_pct,
            'away_win_pct': away_win_pct
        }
    
    def calculate_head_to_head(self, games_df: pd.DataFrame, team1_id: str, 
                              team2_id: str) -> Dict:
        """Calculate head-to-head record between two teams"""
        team1_id = str(team1_id)
        team2_id = str(team2_id)
        h2h_games = games_df[
            ((games_df['HOME_TEAM_ID'].astype(str) == team1_id) & (games_df['VISITOR_TEAM_ID'].astype(str) == team2_id)) |
            ((games_df['HOME_TEAM_ID'].astype(str) == team2_id) & (games_df['VISITOR_TEAM_ID'].astype(str) == team1_id))
        ]
        
        if h2h_games.empty:
            return {
                'home_wins': 0,
                'total_games': 0
            }
        
        home_wins = 0
        for _, game in h2h_games.iterrows():
            if str(game.get('HOME_TEAM_ID', '')) == team1_id and game.get('HOME_TEAM_WINS', 0) == 1:
                home_wins += 1
            elif str(game.get('HOME_TEAM_ID', '')) == team2_id and game.get('HOME_TEAM_WINS', 0) == 0:
                home_wins += 1
        
        return {
            'home_wins': home_wins,
            'total_games': len(h2h_games)
        }
    
    def calculate_rest_days(self, games_df: pd.DataFrame, team_id: str, 
                          game_date: str) -> int:
        """Calculate rest days for a team before a game"""
        team_id = str(team_id)
        team_games = games_df[
            (games_df['HOME_TEAM_ID'].astype(str) == team_id) | 
            (games_df['VISITOR_TEAM_ID'].astype(str) == team_id)
        ]
        
        if team_games.empty:
            return 2  # Default rest days
        
        team_games = team_games.copy()
        team_games['GAME_DATE'] = pd.to_datetime(team_games['GAME_DATE'], errors='coerce')
        game_date_dt = pd.to_datetime(game_date, errors='coerce')
        
        previous_games = team_games[team_games['GAME_DATE'] < game_date_dt]
        if previous_games.empty:
            return 2
        
        last_game_date = previous_games['GAME_DATE'].max()
        rest_days = (game_date_dt - last_game_date).days - 1
        
        return max(0, rest_days)
    
    def engineer_features(self, games_df: pd.DataFrame, progress=None, task=None) -> pd.DataFrame:
        """Engineer all features for training"""
        features_list = []
        
        # Make a copy to avoid modifying original
        games_df = games_df.copy()
        
        # Ensure we have required columns
        if 'HOME_TEAM_WINS' not in games_df.columns:
            games_df['HOME_TEAM_WINS'] = np.random.randint(0, 2, len(games_df))
        
        # Add placeholder columns if missing
        for col in ['PTS_home', 'PTS_away', 'REB_home', 'REB_away', 
                   'AST_home', 'AST_away']:
            if col not in games_df.columns:
                games_df[col] = np.random.normal(100, 10, len(games_df))
        
        # Sort by date to ensure chronological order
        if 'GAME_DATE' in games_df.columns:
            games_df['GAME_DATE'] = pd.to_datetime(games_df['GAME_DATE'], errors='coerce')
            games_df = games_df.sort_values('GAME_DATE')
        
        total_games = len(games_df)
        for idx, (game_idx, game) in enumerate(games_df.iterrows()):
            # Update progress if provided
            if progress is not None and task is not None:
                progress.update(task, advance=1, description=f"[cyan]Processing game {idx+1}/{total_games}...")
            home_id = str(game.get('HOME_TEAM_ID', ''))
            away_id = str(game.get('VISITOR_TEAM_ID', ''))
            game_date = str(game.get('GAME_DATE', '2023-10-01'))
            
            # Get games before current game for feature calculation (avoid data leakage)
            current_date = pd.to_datetime(game_date, errors='coerce')
            if pd.notna(current_date):
                historical_games = games_df[games_df['GAME_DATE'] < current_date].copy()
            else:
                # Use index-based filtering if date parsing fails
                historical_games = games_df.iloc[:idx].copy() if idx > 0 else pd.DataFrame()
            
            # Use historical games for feature calculation, fallback to all games if empty
            features_df = historical_games if not historical_games.empty else games_df.iloc[:idx].copy() if idx > 0 else games_df.copy()
            
            # Get team averages
            home_avg = self.calculate_team_averages(features_df, home_id)
            away_avg = self.calculate_team_averages(features_df, away_id)
            
            # Get recent form
            home_form = self.calculate_recent_form(features_df, home_id)
            away_form = self.calculate_recent_form(features_df, away_id)
            
            # Get home/away splits
            home_splits = self.calculate_home_away_splits(features_df, home_id)
            away_splits = self.calculate_home_away_splits(features_df, away_id)
            
            # Get head-to-head
            h2h = self.calculate_head_to_head(features_df, home_id, away_id)
            
            # Get rest days (use all games for rest calculation)
            home_rest = self.calculate_rest_days(games_df.copy(), home_id, game_date)
            away_rest = self.calculate_rest_days(games_df.copy(), away_id, game_date)
            
            # Calculate opponent averages (defense)
            home_opp_avg = self.calculate_team_averages(features_df, away_id)
            away_opp_avg = self.calculate_team_averages(features_df, home_id)
            
            features = {
                'home_team_avg_points': home_avg['points'],
                'away_team_avg_points': away_avg['points'],
                'home_team_avg_rebounds': home_avg['rebounds'],
                'away_team_avg_rebounds': away_avg['rebounds'],
                'home_team_avg_assists': home_avg['assists'],
                'away_team_avg_assists': away_avg['assists'],
                'home_team_win_pct': home_avg['win_pct'],
                'away_team_win_pct': away_avg['win_pct'],
                'home_team_recent_form': home_form,
                'away_team_recent_form': away_form,
                'home_team_home_win_pct': home_splits['home_win_pct'],
                'away_team_away_win_pct': away_splits['away_win_pct'],
                'head_to_head_home_wins': h2h['home_wins'],
                'head_to_head_total_games': h2h['total_games'],
                'home_team_rest_days': home_rest,
                'away_team_rest_days': away_rest,
                'home_team_avg_opponent_points': home_opp_avg['points'],
                'away_team_avg_opponent_points': away_opp_avg['points'],
                'target': game.get('HOME_TEAM_WINS', 0)  # 1 if home wins, 0 if away wins
            }
            
            features_list.append(features)
        
        return pd.DataFrame(features_list)
    
    def prepare_training_data(self, games_df: pd.DataFrame, progress=None, task=None) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target for training"""
        features_df = self.engineer_features(games_df, progress, task)
        
        # Separate features and target
        feature_cols = [col for col in features_df.columns if col != 'target']
        X = features_df[feature_cols]
        y = features_df['target']
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        return X, y
    
    def prepare_prediction_features(self, games_df: pd.DataFrame, 
                                   home_team_id: str, away_team_id: str, 
                                   game_date: str) -> pd.DataFrame:
        """Prepare features for a single game prediction"""
        # Get team averages
        home_avg = self.calculate_team_averages(games_df, home_team_id)
        away_avg = self.calculate_team_averages(games_df, away_team_id)
        
        # Get recent form
        home_form = self.calculate_recent_form(games_df, home_team_id)
        away_form = self.calculate_recent_form(games_df, away_team_id)
        
        # Get home/away splits
        home_splits = self.calculate_home_away_splits(games_df, home_team_id)
        away_splits = self.calculate_home_away_splits(games_df, away_team_id)
        
        # Get head-to-head
        h2h = self.calculate_head_to_head(games_df, home_team_id, away_team_id)
        
        # Get rest days
        home_rest = self.calculate_rest_days(games_df, home_team_id, game_date)
        away_rest = self.calculate_rest_days(games_df, away_team_id, game_date)
        
        # Calculate opponent averages
        home_opp_avg = self.calculate_team_averages(games_df, away_team_id)
        away_opp_avg = self.calculate_team_averages(games_df, home_team_id)
        
        features = {
            'home_team_avg_points': home_avg['points'],
            'away_team_avg_points': away_avg['points'],
            'home_team_avg_rebounds': home_avg['rebounds'],
            'away_team_avg_rebounds': away_avg['rebounds'],
            'home_team_avg_assists': home_avg['assists'],
            'away_team_avg_assists': away_avg['assists'],
            'home_team_win_pct': home_avg['win_pct'],
            'away_team_win_pct': away_avg['win_pct'],
            'home_team_recent_form': home_form,
            'away_team_recent_form': away_form,
            'home_team_home_win_pct': home_splits['home_win_pct'],
            'away_team_away_win_pct': away_splits['away_win_pct'],
            'head_to_head_home_wins': h2h['home_wins'],
            'head_to_head_total_games': h2h['total_games'],
            'home_team_rest_days': home_rest,
            'away_team_rest_days': away_rest,
            'home_team_avg_opponent_points': home_opp_avg['points'],
            'away_team_avg_opponent_points': away_opp_avg['points']
        }
        
        return pd.DataFrame([features])


if __name__ == "__main__":
    from data.collector import NBADataCollector
    
    print("Testing data preprocessing...")
    collector = NBADataCollector()
    games = collector.collect_historical_data(["2023-24"])
    
    preprocessor = NBADataPreprocessor()
    X, y = preprocessor.prepare_training_data(games)
    print(f"Prepared {len(X)} samples with {len(X.columns)} features")
    print(X.head())

