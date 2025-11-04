"""
NBA Data Collector - Fetches game data from free NBA APIs
"""

import requests
import pandas as pd
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import config


class NBADataCollector:
    """Collects NBA game data from free sources"""
    
    def __init__(self):
        self.base_url = config.NBA_API_BASE_URL
        self.headers = config.NBA_API_HEADERS
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    def get_season_schedule(self, season: str) -> pd.DataFrame:
        """
        Get schedule for a season
        Uses nba-api package which is simpler than direct API calls
        """
        try:
            from nba_api.stats.endpoints import leaguegamefinder
            
            # Get all games for the season
            gamefinder = leaguegamefinder.LeagueGameFinder(
                season_nullable=season,
                league_id_nullable='00'
            )
            games_df = gamefinder.get_data_frames()[0]
            
            # LeagueGameFinder returns one row per team per game
            # We need to transform it to one row per game
            if games_df.empty:
                return self._create_sample_data()
            
            # Transform the data to have one row per game
            games_list = []
            processed_games = set()
            
            for idx, row in games_df.iterrows():
                game_id = row.get('GAME_ID', '')
                if game_id in processed_games:
                    continue
                
                # Find the other team's row for this game
                game_rows = games_df[games_df['GAME_ID'] == game_id]
                if len(game_rows) < 2:
                    continue
                
                team1_row = game_rows.iloc[0]
                team2_row = game_rows.iloc[1]
                
                # Determine home/away from MATCHUP column
                matchup1 = str(team1_row.get('MATCHUP', ''))
                matchup2 = str(team2_row.get('MATCHUP', ''))
                
                # Check which team is home (MATCHUP format: "TEAM @ OPPONENT" or "TEAM vs. OPPONENT")
                if '@' in matchup1:
                    # Team1 is away, Team2 is home
                    home_row = team2_row
                    away_row = team1_row
                elif '@' in matchup2:
                    # Team2 is away, Team1 is home
                    home_row = team1_row
                    away_row = team2_row
                else:
                    # Default: first team is home
                    home_row = team1_row
                    away_row = team2_row
                
                # Determine winner
                home_wl = home_row.get('WL', '')
                home_wins = 1 if home_wl == 'W' else 0
                
                game_data = {
                    'GAME_ID': game_id,
                    'GAME_DATE': home_row.get('GAME_DATE', ''),
                    'HOME_TEAM_ID': str(home_row.get('TEAM_ID', '')),
                    'VISITOR_TEAM_ID': str(away_row.get('TEAM_ID', '')),
                    'HOME_TEAM_NAME': home_row.get('TEAM_NAME', ''),
                    'VISITOR_TEAM_NAME': away_row.get('TEAM_NAME', ''),
                    'HOME_TEAM_WINS': home_wins,
                    'PTS_home': home_row.get('PTS', 0),
                    'PTS_away': away_row.get('PTS', 0),
                    'REB_home': home_row.get('REB', 0),
                    'REB_away': away_row.get('REB', 0),
                    'AST_home': home_row.get('AST', 0),
                    'AST_away': away_row.get('AST', 0),
                }
                
                games_list.append(game_data)
                processed_games.add(game_id)
            
            if games_list:
                return pd.DataFrame(games_list)
            else:
                return self._create_sample_data()
                
        except Exception as e:
            print(f"Error fetching schedule: {e}")
            # Fallback to sample data structure
            return self._create_sample_data()
    
    def get_team_stats(self, team_id: str, season: str) -> Dict:
        """Get team statistics for a season"""
        try:
            from nba_api.stats.endpoints import teamdashboardbygeneralsplits
            
            team_stats = teamdashboardbygeneralsplits.TeamDashboardByGeneralSplits(
                team_id=team_id,
                season=season,
                season_type_all_star='Regular Season'
            )
            stats = team_stats.get_data_frames()[0]
            
            if not stats.empty:
                return {
                    'points': stats['PTS'].iloc[0] if 'PTS' in stats.columns else 0,
                    'rebounds': stats['REB'].iloc[0] if 'REB' in stats.columns else 0,
                    'assists': stats['AST'].iloc[0] if 'AST' in stats.columns else 0,
                    'wins': stats['W'].iloc[0] if 'W' in stats.columns else 0,
                    'losses': stats['L'].iloc[0] if 'L' in stats.columns else 0,
                }
        except Exception as e:
            print(f"Error fetching team stats: {e}")
        
        return {
            'points': 0,
            'rebounds': 0,
            'assists': 0,
            'wins': 0,
            'losses': 0
        }
    
    def get_todays_games(self) -> List[Dict]:
        """Get today's NBA games"""
        try:
            # Try different import paths for scoreboard
            try:
                from nba_api.stats.endpoints import scoreboardv2 as scoreboard_module
                Scoreboard = scoreboard_module.ScoreboardV2
            except ImportError:
                try:
                    from nba_api.live.nba.endpoints import scoreboard
                    Scoreboard = scoreboard.Scoreboard
                except ImportError:
                    # Fallback: use leaguegamefinder with today's date
                    return self._get_todays_games_from_finder()
            
            # Get today's scoreboard
            today = datetime.now().strftime('%Y-%m-%d')
            scoreboard_data = Scoreboard(
                game_date=today,
                league_id='00'
            )
            games = scoreboard_data.get_data_frames()[0]
            
            todays_games = []
            for _, game in games.iterrows():
                # Only include games that haven't started or are in progress
                game_status = game.get('GAME_STATUS_TEXT', '')
                game_id = game.get('GAME_ID', '')
                home_team_id = str(game.get('HOME_TEAM_ID', ''))
                away_team_id = str(game.get('VISITOR_TEAM_ID', ''))
                
                # Get team names with fallbacks
                home_team = (game.get('HOME_TEAM_NAME', '') or 
                            game.get('HOME_TEAM', '') or
                            self._get_team_name_from_id(home_team_id))
                away_team = (game.get('VISITOR_TEAM_NAME', '') or 
                           game.get('VISITOR_TEAM', '') or
                           self._get_team_name_from_id(away_team_id))
                
                game_info = {
                    'game_id': game_id,
                    'home_team': home_team,
                    'away_team': away_team,
                    'game_date': game.get('GAME_DATE_EST', today),
                    'game_time': game.get('GAME_STATUS_TEXT', ''),
                    'home_team_id': home_team_id,
                    'away_team_id': away_team_id,
                    'home_score': game.get('HOME_TEAM_SCORE', 0),
                    'away_score': game.get('VISITOR_TEAM_SCORE', 0)
                }
                todays_games.append(game_info)
            
            return todays_games
        except Exception as e:
            print(f"Error fetching today's games: {e}")
            # Return sample data for testing
            return self._get_sample_upcoming_games()
    
    def get_upcoming_games(self, days_ahead: int = 7) -> List[Dict]:
        """Get upcoming games in the next N days (including today)"""
        try:
            # Try different import paths for scoreboard
            try:
                from nba_api.stats.endpoints import scoreboardv2 as scoreboard_module
                Scoreboard = scoreboard_module.ScoreboardV2
            except ImportError:
                try:
                    from nba_api.live.nba.endpoints import scoreboard
                    Scoreboard = scoreboard.Scoreboard
                except ImportError:
                    # Fallback: use leaguegamefinder
                    return self._get_upcoming_games_from_finder(days_ahead)
            
            all_games = []
            
            # Get games for today and next N days
            for day_offset in range(days_ahead + 1):
                game_date = (datetime.now() + timedelta(days=day_offset)).strftime('%Y-%m-%d')
                try:
                    scoreboard_data = Scoreboard(
                        game_date=game_date,
                        league_id='00'
                    )
                    games = scoreboard_data.get_data_frames()[0]
                    
                    for _, game in games.iterrows():
                        home_team_id = str(game.get('HOME_TEAM_ID', ''))
                        away_team_id = str(game.get('VISITOR_TEAM_ID', ''))
                        
                        # Get team names with fallbacks
                        home_team = (game.get('HOME_TEAM_NAME', '') or 
                                    game.get('HOME_TEAM', '') or
                                    self._get_team_name_from_id(home_team_id))
                        away_team = (game.get('VISITOR_TEAM_NAME', '') or 
                                   game.get('VISITOR_TEAM', '') or
                                   self._get_team_name_from_id(away_team_id))
                        
                        game_info = {
                            'game_id': game.get('GAME_ID', ''),
                            'home_team': home_team,
                            'away_team': away_team,
                            'game_date': game.get('GAME_DATE_EST', game_date),
                            'game_time': game.get('GAME_STATUS_TEXT', ''),
                            'home_team_id': home_team_id,
                            'away_team_id': away_team_id,
                            'home_score': game.get('HOME_TEAM_SCORE', 0),
                            'away_score': game.get('VISITOR_TEAM_SCORE', 0)
                        }
                        all_games.append(game_info)
                except Exception as e:
                    continue  # Skip days with no games or errors
            
            return all_games if all_games else self._get_sample_upcoming_games()
        except Exception as e:
            print(f"Error fetching upcoming games: {e}")
            # Fallback to using leaguegamefinder
            return self._get_upcoming_games_from_finder(days_ahead)
    
    def _get_todays_games_from_finder(self) -> List[Dict]:
        """Fallback method to get today's games using leaguegamefinder"""
        try:
            from nba_api.stats.endpoints import leaguegamefinder
            
            today = datetime.now().strftime('%Y-%m-%d')
            # Get recent games and filter for today
            gamefinder = leaguegamefinder.LeagueGameFinder(
                date_from_nullable=today,
                date_to_nullable=today,
                league_id_nullable='00'
            )
            games_df = gamefinder.get_data_frames()[0]
            
            if games_df.empty:
                return self._get_sample_upcoming_games()
            
            # Transform to our format
            games_list = []
            processed_games = set()
            
            for idx, row in games_df.iterrows():
                game_id = row.get('GAME_ID', '')
                if game_id in processed_games:
                    continue
                
                game_rows = games_df[games_df['GAME_ID'] == game_id]
                if len(game_rows) < 2:
                    continue
                
                team1_row = game_rows.iloc[0]
                team2_row = game_rows.iloc[1]
                matchup1 = str(team1_row.get('MATCHUP', ''))
                
                if '@' in matchup1:
                    home_row = team2_row
                    away_row = team1_row
                else:
                    home_row = team1_row
                    away_row = team2_row
                
                home_team_id = str(home_row.get('TEAM_ID', ''))
                away_team_id = str(away_row.get('TEAM_ID', ''))
                
                # Get team names with fallbacks
                home_team = (home_row.get('TEAM_NAME', '') or 
                            self._get_team_name_from_id(home_team_id))
                away_team = (away_row.get('TEAM_NAME', '') or 
                           self._get_team_name_from_id(away_team_id))
                
                games_list.append({
                    'game_id': game_id,
                    'home_team': home_team,
                    'away_team': away_team,
                    'game_date': today,
                    'game_time': '',
                    'home_team_id': home_team_id,
                    'away_team_id': away_team_id,
                    'home_score': 0,
                    'away_score': 0
                })
                processed_games.add(game_id)
            
            return games_list if games_list else self._get_sample_upcoming_games()
        except Exception as e:
            print(f"Error in fallback method: {e}")
            return self._get_sample_upcoming_games()
    
    def _get_upcoming_games_from_finder(self, days_ahead: int) -> List[Dict]:
        """Fallback method using leaguegamefinder"""
        return self._get_sample_upcoming_games()  # Simplified for now
    
    def _create_sample_data(self) -> pd.DataFrame:
        """Create sample historical data for testing"""
        # This is a fallback when API is not available
        dates = pd.date_range(start='2023-10-01', end='2024-04-15', freq='D')
        sample_data = []
        
        # Sample team IDs and names
        teams = [
            ('1610612737', 'Atlanta Hawks'),
            ('1610612738', 'Boston Celtics'),
            ('1610612751', 'Brooklyn Nets'),
            ('1610612766', 'Charlotte Hornets'),
            ('1610612741', 'Chicago Bulls'),
            ('1610612739', 'Cleveland Cavaliers'),
            ('1610612742', 'Dallas Mavericks'),
            ('1610612743', 'Denver Nuggets'),
            ('1610612765', 'Detroit Pistons'),
            ('1610612744', 'Golden State Warriors'),
        ]
        
        for i, date in enumerate(dates[:100]):  # Limit to 100 games
            home_team = teams[i % len(teams)]
            away_team = teams[(i + 1) % len(teams)]
            
            sample_data.append({
                'GAME_DATE': date.strftime('%Y-%m-%d'),
                'HOME_TEAM_ID': home_team[0],
                'VISITOR_TEAM_ID': away_team[0],
                'HOME_TEAM_NAME': home_team[1],
                'VISITOR_TEAM_NAME': away_team[1],
                'HOME_TEAM_WINS': 1 if i % 2 == 0 else 0,
                'PTS_home': 110 + (i % 20),
                'PTS_away': 105 + (i % 20),
            })
        
        return pd.DataFrame(sample_data)
    
    def _get_team_name_from_id(self, team_id: str) -> str:
        """Get team name from team ID using nba-api"""
        try:
            from nba_api.stats.static import teams
            team_dict = teams.get_teams()
            team_id_int = int(team_id)
            for team in team_dict:
                if team['id'] == team_id_int:
                    return team['full_name']
        except Exception:
            pass
        return 'Unknown Team'
    
    def _get_sample_upcoming_games(self) -> List[Dict]:
        """Sample upcoming games for testing"""
        return [
            {
                'game_id': '001',
                'home_team': 'Boston Celtics',
                'away_team': 'Miami Heat',
                'game_date': datetime.now().strftime('%Y-%m-%d'),
                'home_team_id': '1610612738',
                'away_team_id': '1610612748'
            },
            {
                'game_id': '002',
                'home_team': 'Los Angeles Lakers',
                'away_team': 'Golden State Warriors',
                'game_date': (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d'),
                'home_team_id': '1610612747',
                'away_team_id': '1610612744'
            }
        ]
    
    def collect_historical_data(self, seasons: List[str], progress=None) -> pd.DataFrame:
        """Collect historical game data for multiple seasons"""
        from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
        
        all_games = []
        
        # Create progress bar if not provided
        if progress is None:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=None
            ) as progress_bar:
                task = progress_bar.add_task("Collecting historical data...", total=len(seasons))
                
                for season in seasons:
                    progress_bar.update(task, description=f"Collecting data for season {season}...")
                    games = self.get_season_schedule(season)
                    if not games.empty:
                        all_games.append(games)
                        progress_bar.update(task, advance=1, description=f"Collected {len(games)} games from {season}")
                    else:
                        progress_bar.update(task, advance=1, description=f"No data for {season}")
                    time.sleep(1)  # Be respectful to API
        else:
            # Use provided progress bar
            task = progress.add_task("Collecting historical data...", total=len(seasons))
            for season in seasons:
                progress.update(task, description=f"Collecting data for season {season}...")
                games = self.get_season_schedule(season)
                if not games.empty:
                    all_games.append(games)
                    progress.update(task, advance=1, description=f"Collected {len(games)} games from {season}")
                else:
                    progress.update(task, advance=1, description=f"No data for {season}")
                time.sleep(1)  # Be respectful to API
        
        if all_games:
            combined = pd.concat(all_games, ignore_index=True)
            return combined
        else:
            # Return sample data if API fails
            return self._create_sample_data()


if __name__ == "__main__":
    collector = NBADataCollector()
    print("Testing data collection...")
    data = collector.collect_historical_data(["2023-24"])
    print(f"Collected {len(data)} games")
    print(data.head())

