import pandas as pd
from src.data_loader import load_all_data

class FeatureEngineer:
    def __init__(self, data):
        self.data = data.copy()
        
    def prepare_features(self):
        # Ensure Date is datetime
        self.data['Date'] = pd.to_datetime(self.data['Date'], dayfirst=True)
        self.data = self.data.sort_values('Date')
        
        # Create team-centric stats
        feature_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']
        df = self.data[feature_cols].copy()
        
        # Calculate Rolling Stats
        # We need to reshape to (Date, Team, GoalsFor, GoalsAgainst, Result)
        home_df = df[['Date', 'HomeTeam', 'FTHG', 'FTAG', 'FTR']].rename(
            columns={'HomeTeam': 'Team', 'FTHG': 'GoalsFor', 'FTAG': 'GoalsAgainst'}
        )
        home_df['IsHome'] = 1
        home_df['Points'] = home_df['FTR'].map({'H': 3, 'D': 1, 'A': 0})
        
        away_df = df[['Date', 'AwayTeam', 'FTAG', 'FTHG', 'FTR']].rename(
            columns={'AwayTeam': 'Team', 'FTAG': 'GoalsFor', 'FTHG': 'GoalsAgainst'}
        )
        away_df['IsHome'] = 0
        away_df['Points'] = away_df['FTR'].map({'A': 3, 'D': 1, 'H': 0})
        
        team_stats = pd.concat([home_df, away_df]).sort_values(['Team', 'Date'])
        
        # Calculate rolling averages for the last 5 games
        # We assume the dataframe is sorted by Date within each Team group
        # Shift 1 to ensure we only use past data
        rolling_features = team_stats.groupby('Team')[['GoalsFor', 'GoalsAgainst', 'Points']].apply(
            lambda x: x.shift(1).rolling(window=5, min_periods=3).mean()
        ).reset_index()
        
        # The groupby operation keeps the original index or creates a complex one depending on pandas version/settings
        # Let's be explicit about merging back
        
        # Re-merge with team_stats to get Date/Team context back easily if index was messy
        # Actually, simpler way:
        team_stats[['AvgGF', 'AvgGA', 'AvgPoints']] = team_stats.groupby('Team')[['GoalsFor', 'GoalsAgainst', 'Points']].transform(
            lambda x: x.shift(1).rolling(window=5, min_periods=3).mean()
        )
        
        # Now merge these stats back to the original match data for both Home and Away teams
        
        # Merge Home Stats
        home_stats = team_stats[team_stats['IsHome'] == 1][['Date', 'Team', 'AvgGF', 'AvgGA', 'AvgPoints']].rename(
            columns={'Team': 'HomeTeam', 'AvgGF': 'HomeAvgGF', 'AvgGA': 'HomeAvgGA', 'AvgPoints': 'HomeAvgPoints'}
        )
        
        # Merge Away Stats
        away_stats = team_stats[team_stats['IsHome'] == 0][['Date', 'Team', 'AvgGF', 'AvgGA', 'AvgPoints']].rename(
            columns={'Team': 'AwayTeam', 'AvgGF': 'AwayAvgGF', 'AvgGA': 'AwayAvgGA', 'AvgPoints': 'AwayAvgPoints'}
        )
        
        # Merge into main dataframe
        # Note: Merging on Date and Team. Dates must utilize the same object type (datetime64[ns])
        self.data = pd.merge(self.data, home_stats, on=['Date', 'HomeTeam'], how='left')
        self.data = pd.merge(self.data, away_stats, on=['Date', 'AwayTeam'], how='left')
        
        # Encode Target
        # Simple mapping: H=0, D=1, A=2 ? Or H=1, D=0, A=-1? 
        # Scikit-learn expects integers. H=2, D=1, A=0 (Home Win > Draw > Loss) or just categorical 0,1,2
        self.data['Target'] = self.data['FTR'].map({'H': 0, 'D': 1, 'A': 2})
        
        # Encode Teams (optional, but Random Forest handle simpler with Label Encoding)
        # We can use .astype('category').cat.codes for a quick solution
        self.data['HomeTeamCode'] = self.data['HomeTeam'].astype('category').cat.codes
        self.data['AwayTeamCode'] = self.data['AwayTeam'].astype('category').cat.codes
        
        # Drop rows with NaN (first few games of season)
        self.data = self.data.dropna(subset=['HomeAvgGF', 'AwayAvgGF', 'Target'])
        
        return self.data

if __name__ == "__main__":
    raw_data = load_all_data()
    if raw_data is not None:
        engineer = FeatureEngineer(raw_data)
        processed_data = engineer.prepare_features()
        
        print("\nProcessed Data Head:")
        print(processed_data[['Date', 'HomeTeam', 'AwayTeam', 'HomeAvgPoints', 'AwayAvgPoints', 'Target']].head())
        print(f"\nTotal samples: {len(processed_data)}")
        
        # Save processed data for model
        processed_data.to_csv("data/processed_data.csv", index=False)
