"""
Rich Terminal UI for NBA Betting Predictor
"""

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.text import Text
from rich.live import Live
from rich import box
import time
from typing import List, Dict
from predictor import NBAPredictor
import config


class NBATerminalUI:
    """Rich terminal UI for displaying NBA predictions"""
    
    def __init__(self):
        self.console = Console()
        self.predictor = NBAPredictor()
    
    def _get_team_name_from_id(self, team_id: str) -> str:
        """Get team name from team ID using nba-api"""
        try:
            from nba_api.stats.static import teams
            team_dict = teams.get_teams()
            try:
                team_id_int = int(team_id)
                for team in team_dict:
                    if team['id'] == team_id_int:
                        return team['full_name']
            except ValueError:
                pass
        except Exception:
            pass
        return 'Unknown Team'
    
    def get_confidence_color(self, confidence: float) -> str:
        """Get color based on confidence level"""
        if confidence >= config.CONFIDENCE_THRESHOLDS['high']:
            return "green"
        elif confidence >= config.CONFIDENCE_THRESHOLDS['medium']:
            return "yellow"
        else:
            return "red"
    
    def create_games_table(self, predictions: List[Dict], title: str = "Upcoming NBA Game Predictions") -> Table:
        """Create table showing game predictions"""
        table = Table(title=title, box=box.ROUNDED, show_header=True, expand=True)
        
        table.add_column("Away Team", style="cyan", width=28, no_wrap=True)
        table.add_column("Home Team", style="cyan", width=28, no_wrap=True)
        table.add_column("Predicted Winner", style="bold", width=28, no_wrap=True)
        table.add_column("Confidence", width=14, justify="center")
        table.add_column("Home Win %", width=14, justify="center")
        table.add_column("Away Win %", width=14, justify="center")
        
        for pred in predictions:
            game = pred.get('game', {})
            
            # Get team names with multiple fallbacks
            away_team = (game.get('away_team') or 
                       game.get('VISITOR_TEAM_NAME') or 
                       game.get('away_team_name') or
                       'Away Team')
            home_team = (game.get('home_team') or 
                        game.get('HOME_TEAM_NAME') or
                        game.get('home_team_name') or
                        'Home Team')
            
            # If still default values, try to get from team IDs
            if away_team == 'Away Team' and game.get('away_team_id'):
                away_team = self._get_team_name_from_id(game.get('away_team_id'))
            if home_team == 'Home Team' and game.get('home_team_id'):
                home_team = self._get_team_name_from_id(game.get('home_team_id'))
            
            winner = pred['predicted_winner'].upper()
            confidence = pred['confidence']
            home_prob = pred['home_win_probability']
            away_prob = pred['away_win_probability']
            
            confidence_color = self.get_confidence_color(confidence)
            
            # Format winner display
            if winner.upper() == 'HOME':
                winner_display = f"[bold green]{home_team}[/bold green]"
            else:
                winner_display = f"[bold green]{away_team}[/bold green]"
            
            table.add_row(
                away_team,
                home_team,
                winner_display,
                f"[{confidence_color}]{confidence:.1%}[/{confidence_color}]",
                f"{home_prob:.1%}",
                f"{away_prob:.1%}"
            )
        
        return table
    
    def create_model_votes_panel(self, predictions: List[Dict]) -> Panel:
        """Create panel showing individual model votes"""
        if not predictions:
            return Panel("No predictions available", title="Model Votes", width=50)
        
        # Use first prediction's model votes as example
        pred = predictions[0]
        game = pred['game']
        model_votes = pred['model_votes']
        
        # Get team names
        away_team = (game.get('away_team') or 
                    game.get('VISITOR_TEAM_NAME') or 
                    'Unknown')
        home_team = (game.get('home_team') or 
                    game.get('HOME_TEAM_NAME') or
                    'Unknown')
        
        content = Text()
        content.append(f"Game: {away_team} @ {home_team}\n\n", style="bold")
        
        for model_name, vote_data in model_votes.items():
            vote = vote_data['vote']
            conf = vote_data['confidence']
            color = "green" if conf >= 0.6 else "yellow" if conf >= 0.5 else "red"
            
            display_name = model_name.replace('_', ' ').title()
            vote_team = home_team if vote == 'home' else away_team
            
            content.append(f"{display_name:25s} ", style="cyan")
            content.append(f"→ {vote_team:30s} ", style="bold")
            content.append(f"({conf:.1%})\n", style=color)
        
        # Show ensemble vote
        ensemble_vote_team = home_team if pred['predicted_winner'] == 'home' else away_team
        content.append(f"\n{'Ensemble':25s} ", style="bold cyan")
        content.append(f"→ {ensemble_vote_team:30s} ", style="bold")
        content.append(f"({pred['confidence']:.1%})", style=self.get_confidence_color(pred['confidence']))
        
        return Panel(content, title="Model Votes Breakdown", border_style="blue", width=80)
    
    def create_feature_importance_panel(self, predictions: List[Dict]) -> Panel:
        """Create panel showing feature importance"""
        if not predictions:
            return Panel("No predictions available", title="Feature Importance", width=100)
        
        # Use first prediction's feature importance
        pred = predictions[0]
        importance = pred.get('feature_importance', {})
        
        if not importance:
            return Panel("Feature importance not available", title="Feature Importance", width=100)
        
        # Sort by importance
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
        
        content = Text()
        content.append("Top 10 Most Important Features:\n\n", style="bold")
        
        for i, (feature, score) in enumerate(sorted_features, 1):
            # Color based on importance
            if score > 0.1:
                color = "green"
            elif score > 0.05:
                color = "yellow"
            else:
                color = "white"
            
            # Format feature name for better readability
            feature_display = feature.replace('_', ' ').title()
            
            content.append(f"{i:2d}. ", style="dim")
            content.append(f"{feature_display:45s} ", style="cyan")
            content.append(f"{score:.4f}\n", style=color)
        
        return Panel(content, title="Feature Importance", border_style="green", width=100)
    
    def create_layout(self, predictions: List[Dict], is_today: bool = True) -> Layout:
        """Create main layout"""
        layout = Layout()
        
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="main", ratio=2),
            Layout(name="bottom", ratio=1)
        )
        
        layout["main"].split_row(
            Layout(name="games", ratio=3),
            Layout(name="votes", ratio=2)
        )
        
        # Header
        header_text = Text("NBA Ensemble Betting Predictor", style="bold blue", justify="center")
        layout["header"].update(Panel(header_text, border_style="blue", expand=True))
        
        # Games table
        table_title = "Today's NBA Game Predictions" if is_today else "Upcoming NBA Game Predictions"
        games_table = self.create_games_table(predictions, title=table_title)
        layout["games"].update(games_table)
        
        # Model votes
        votes_panel = self.create_model_votes_panel(predictions)
        layout["votes"].update(votes_panel)
        
        # Feature importance
        importance_panel = self.create_feature_importance_panel(predictions)
        layout["bottom"].update(importance_panel)
        
        return layout
    
    def display(self, predictions: List[Dict] = None, show_today: bool = True):
        """Display predictions in terminal"""
        if predictions is None:
            if show_today:
                predictions = self.predictor.predict_todays_games()
            else:
                predictions = self.predictor.predict_upcoming_games(days_ahead=7)
        
        if not predictions:
            if show_today:
                self.console.print("[yellow]No games scheduled for today.[/yellow]")
            else:
                self.console.print("[red]No upcoming games found or predictions unavailable[/red]")
            return
        
        layout = self.create_layout(predictions, is_today=show_today)
        self.console.print(layout)
    
    def run_live(self, refresh_interval: int = None):
        """Run live updating display"""
        if refresh_interval is None:
            refresh_interval = config.UI_REFRESH_RATE
        
        try:
            with Live(auto_refresh=False) as live:
                while True:
                    predictions = self.predictor.predict_upcoming_games(days_ahead=7)
                    layout = self.create_layout(predictions, is_today=False)
                    live.update(layout)
                    time.sleep(refresh_interval)
        except KeyboardInterrupt:
            self.console.print("\n[yellow]Exiting...[/yellow]")


if __name__ == "__main__":
    ui = NBATerminalUI()
    ui.display()

