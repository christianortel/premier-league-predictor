import pandas as pd
import os
import requests

def download_data(season):
    """
    Downloads EPL data for a specific season from football-data.co.uk.
    Season format should be like '2324' for 2023-2024 season.
    """
    url = f"https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
    save_path = f"data/E0_{season}.csv"
    
    if os.path.exists(save_path):
        print(f"Data for season {season} already exists.")
        return pd.read_csv(save_path)
        
    print(f"Downloading data for season {season}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        # Ensure data directory exists
        os.makedirs("data", exist_ok=True)
        
        with open(save_path, "wb") as f:
            f.write(response.content)
            
        return pd.read_csv(save_path)
    except Exception as e:
        print(f"Error downloading data: {e}")
        return None

def load_all_data(seasons=['2021', '2122', '2223', '2324', '2425']):
    """
    Loads and concatenates data from multiple seasons.
    """
    dfs = []
    for season in seasons:
        df = download_data(season)
        if df is not None:
            # Add season column for reference
            df['Season'] = season
            dfs.append(df)
            
    if not dfs:
        return None
        
    combined_df = pd.concat(dfs, ignore_index=True)
    
    # Standardize/Clean
    # Keep only relevant columns if needed, or handle later
    # 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', etc.
    
    # Convert Date to datetime. Football-data format is usually DD/MM/YYYY
    combined_df['Date'] = pd.to_datetime(combined_df['Date'], dayfirst=True, errors='coerce')
    
    print(f"Total matches loaded: {len(combined_df)}")
    return combined_df

if __name__ == "__main__":
    df = load_all_data()
    if df is not None:
        print(df.head())
        print(df.columns)
