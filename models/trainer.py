"""
Model Trainer - Trains the ensemble model on historical data
"""

import os
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, MofNCompleteColumn
from data.collector import NBADataCollector
from data.preprocessor import NBADataPreprocessor
from models.ensemble import NBAEnsemble
import config


def train_models():
    """Train ensemble models on historical data"""
    console = Console()
    console.print("=" * 60, style="bold blue")
    console.print("NBA Betting Predictor - Model Training", style="bold blue")
    console.print("=" * 60, style="bold blue")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        # Collect data
        collector = NBADataCollector()
        games_df = collector.collect_historical_data(config.SEASONS_TO_FETCH, progress)
        
        if len(games_df) < config.MIN_GAMES_FOR_TRAINING:
            console.print(f"[yellow]Warning: Only {len(games_df)} games available. Need at least {config.MIN_GAMES_FOR_TRAINING} for training.")
        
        # Preprocess data
        task2 = progress.add_task("[cyan]Preprocessing data and engineering features...", total=len(games_df))
        preprocessor = NBADataPreprocessor()
        X, y = preprocessor.prepare_training_data(games_df, progress, task2)
        progress.update(task2, completed=True, description=f"[green]Prepared {len(X)} samples with {len(X.columns)} features")
        
        # Train models
        task3 = progress.add_task("[cyan]Training ensemble models...", total=4)
        ensemble = NBAEnsemble()
        ensemble.train(X, y, progress, task3)
        progress.update(task3, completed=True, description="[green]All models trained successfully")
        
        # Save models
        task4 = progress.add_task("[cyan]Saving trained models...", total=None)
        os.makedirs(config.TRAINED_MODELS_DIR, exist_ok=True)
        model_path = os.path.join(config.TRAINED_MODELS_DIR, "ensemble_model.pkl")
        ensemble.save(model_path)
        progress.update(task4, completed=True, description="[green]Models saved")
    
    # Display feature importance
    console.print("\n[bold]Feature Importance (Top 10):[/bold]")
    importance = ensemble.get_feature_importance()
    if 'average' in importance:
        sorted_features = sorted(importance['average'].items(), key=lambda x: x[1], reverse=True)
        for i, (feature, score) in enumerate(sorted_features[:10], 1):
            console.print(f"  {i:2d}. {feature:30s} {score:.4f}")
    
    console.print("\n" + "=" * 60, style="bold green")
    console.print("Training complete!", style="bold green")
    console.print("=" * 60, style="bold green")
    
    return ensemble


if __name__ == "__main__":
    train_models()

