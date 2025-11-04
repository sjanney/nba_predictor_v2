"""
Prediction System - Orchestrates predictions for upcoming games
"""

import os
from typing import List, Dict
from data.collector import NBADataCollector
from data.preprocessor import NBADataPreprocessor
from models.ensemble import NBAEnsemble
import config


class NBAPredictor:
    """Main prediction system"""
    
    def __init__(self, model_path: str = None):
        self.collector = NBADataCollector()
        self.preprocessor = NBADataPreprocessor()
        self.ensemble = NBAEnsemble()
        
        # Load trained model
        if model_path is None:
            model_path = os.path.join(config.TRAINED_MODELS_DIR, "ensemble_model.pkl")
        
        if os.path.exists(model_path):
            self.ensemble.load(model_path)
            print(f"Loaded trained model from {model_path}")
        else:
            print(f"Warning: Model not found at {model_path}")
            print("Please train models first using: python models/trainer.py")
    
    def predict_game(self, home_team_id: str, away_team_id: str, 
                    game_date: str, historical_data: any = None) -> Dict:
        """
        Predict outcome for a single game
        
        Returns:
            Dictionary with prediction, confidence, model votes, and feature importance
        """
        # Get historical data if not provided
        if historical_data is None:
            historical_data = self.collector.collect_historical_data(config.SEASONS_TO_FETCH)
        
        # Prepare features
        features = self.preprocessor.prepare_prediction_features(
            historical_data, home_team_id, away_team_id, game_date
        )
        
        # Get ensemble prediction
        ensemble_proba = self.ensemble.predict_proba(features)
        ensemble_pred = self.ensemble.predict(features)
        
        # Get individual model predictions
        individual_preds, individual_probas = self.ensemble.get_individual_predictions(features)
        
        # Get feature importance
        feature_importance = self.ensemble.get_feature_importance()
        
        # Calculate confidence (probability of predicted outcome)
        confidence = max(ensemble_proba[0])
        
        # Determine predicted winner
        predicted_winner = "home" if ensemble_pred[0] == 1 else "away"
        
        # Format model votes
        model_votes = {}
        for model_name, pred in individual_preds.items():
            model_votes[model_name] = {
                'vote': 'home' if pred == 1 else 'away',
                'confidence': max(individual_probas[model_name])
            }
        
        return {
            'predicted_winner': predicted_winner,
            'confidence': confidence,
            'home_win_probability': ensemble_proba[0][1],
            'away_win_probability': ensemble_proba[0][0],
            'model_votes': model_votes,
            'feature_importance': feature_importance.get('average', {}),
            'ensemble_votes': {
                'home': sum(1 for v in model_votes.values() if v['vote'] == 'home'),
                'away': sum(1 for v in model_votes.values() if v['vote'] == 'away')
            }
        }
    
    def predict_todays_games(self) -> List[Dict]:
        """Predict outcomes for today's NBA games"""
        from rich.console import Console
        from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
        
        console = Console()
        
        # Get today's games
        todays_games = self.collector.get_todays_games()
        
        if not todays_games:
            console.print("[yellow]No games scheduled for today.[/yellow]")
            return []
        
        # Get historical data once
        console.print("[cyan]Loading historical data...[/cyan]")
        historical_data = self.collector.collect_historical_data(config.SEASONS_TO_FETCH)
        
        predictions = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console
        ) as progress:
            task = progress.add_task("[cyan]Predicting games...", total=len(todays_games))
            
            for game in todays_games:
                home_team_id = game.get('home_team_id', '')
                away_team_id = game.get('away_team_id', '')
                game_date = game.get('game_date', '')
                
                if not home_team_id or not away_team_id:
                    progress.update(task, advance=1)
                    continue
                
                progress.update(task, description=f"[cyan]Predicting {game.get('away_team', 'Away')} @ {game.get('home_team', 'Home')}...")
                
                prediction = self.predict_game(
                    home_team_id, away_team_id, game_date, historical_data
                )
                
                # Add game info to prediction
                prediction['game'] = game
                predictions.append(prediction)
                
                progress.update(task, advance=1)
        
        return predictions
    
    def predict_upcoming_games(self, days_ahead: int = 7) -> List[Dict]:
        """Predict outcomes for upcoming games"""
        from rich.console import Console
        from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
        
        console = Console()
        
        # Get upcoming games
        console.print(f"[cyan]Fetching upcoming games (next {days_ahead} days)...[/cyan]")
        upcoming_games = self.collector.get_upcoming_games(days_ahead)
        
        if not upcoming_games:
            console.print("[yellow]No upcoming games found.[/yellow]")
            return []
        
        # Get historical data once
        console.print("[cyan]Loading historical data...[/cyan]")
        historical_data = self.collector.collect_historical_data(config.SEASONS_TO_FETCH)
        
        predictions = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console
        ) as progress:
            task = progress.add_task("[cyan]Predicting games...", total=len(upcoming_games))
            
            for game in upcoming_games:
                home_team_id = game.get('home_team_id', '')
                away_team_id = game.get('away_team_id', '')
                game_date = game.get('game_date', '')
                home_team = game.get('home_team', 'Unknown')
                away_team = game.get('away_team', 'Unknown')
                
                if not home_team_id or not away_team_id:
                    progress.update(task, advance=1)
                    continue
                
                progress.update(task, description=f"[cyan]Predicting {away_team} @ {home_team}...")
                
                prediction = self.predict_game(
                    home_team_id, away_team_id, game_date, historical_data
                )
                
                # Add game info to prediction
                prediction['game'] = game
                predictions.append(prediction)
                
                progress.update(task, advance=1)
        
        return predictions


if __name__ == "__main__":
    print("Testing prediction system...")
    predictor = NBAPredictor()
    
    # Test with sample game
    predictions = predictor.predict_upcoming_games(days_ahead=1)
    
    for pred in predictions:
        game = pred['game']
        print(f"\n{game['away_team']} @ {game['home_team']}")
        print(f"Predicted Winner: {pred['predicted_winner'].upper()}")
        print(f"Confidence: {pred['confidence']:.2%}")
        print(f"Model Votes: {pred['ensemble_votes']}")

