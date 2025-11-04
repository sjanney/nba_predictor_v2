"""
Main entry point for NBA Betting Predictor
"""

import argparse
from ui.terminal_app import NBATerminalUI
from models.trainer import train_models
import config


def main():
    parser = argparse.ArgumentParser(description="NBA Ensemble Betting Predictor")
    parser.add_argument(
        '--train',
        action='store_true',
        help='Train models on historical data'
    )
    parser.add_argument(
        '--live',
        action='store_true',
        help='Run with live updates'
    )
    parser.add_argument(
        '--days',
        type=int,
        default=None,
        help='Number of days ahead to predict (default: 7 days)'
    )
    
    args = parser.parse_args()
    
    if args.train:
        train_models()
    else:
        from rich.console import Console
        console = Console()
        console.print("[bold blue]NBA Ensemble Betting Predictor[/bold blue]")
        console.print("=" * 60, style="blue")
        
        ui = NBATerminalUI()
        
        if args.live:
            console.print("[yellow]Running in live mode. Press Ctrl+C to exit.[/yellow]")
            ui.run_live()
        else:
            # Show upcoming games by default (7 days), or specified days
            days_ahead = args.days if args.days is not None else 7
            predictions = ui.predictor.predict_upcoming_games(days_ahead=days_ahead)
            ui.display(predictions, show_today=False)


if __name__ == "__main__":
    main()

