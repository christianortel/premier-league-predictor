import streamlit as st
import pandas as pd
import joblib

# Load Model and Data
@st.cache_resource
def load_model():
    return joblib.load("data/model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("data/processed_data.csv")

st.title("⚽ Premier League Match Predictor")

try:
    model = load_model()
    data = load_data()
except FileNotFoundError:
    st.error("Model or data not found. Please run the training script first.")
    st.stop()

# Get unique teams
teams = sorted(data['HomeTeam'].unique())

col1, col2 = st.columns(2)

with col1:
    home_team = st.selectbox("Home Team", teams, index=0)

with col2:
    # Filter away team to exclude home team
    away_teams = [t for t in teams if t != home_team]
    away_team = st.selectbox("Away Team", away_teams, index=0)

if st.button("Predict Match Outcome"):
    # Get latest stats for selected teams
    # We take the last available row for each team to represent their 'current form'
    # Note: This is an approximation. Ideally we'd calculate form from the very latest games.
    
    home_stats = data[data['HomeTeam'] == home_team].iloc[-1]
    away_stats = data[data['AwayTeam'] == away_team].iloc[-1]
    
    # Prepare input vector
    # Features: ['HomeAvgGF', 'HomeAvgGA', 'HomeAvgPoints', 'AwayAvgGF', 'AwayAvgGA', 'AwayAvgPoints', 'HomeTeamCode', 'AwayTeamCode']
    
    input_data = pd.DataFrame({
        'HomeAvgGF': [home_stats['HomeAvgGF']],
        'HomeAvgGA': [home_stats['HomeAvgGA']],
        'HomeAvgPoints': [home_stats['HomeAvgPoints']],
        'AwayAvgGF': [away_stats['AwayAvgGF']],
        'AwayAvgGA': [away_stats['AwayAvgGA']],
        'AwayAvgPoints': [away_stats['AwayAvgPoints']],
        'HomeTeamCode': [home_stats['HomeTeamCode']],
        'AwayTeamCode': [away_stats['AwayTeamCode']]
    })
    
    # Predict
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    
    # Mapping
    result_map = {0: 'Home Win', 1: 'Draw', 2: 'Away Win'}
    
    st.subheader(f"Prediction: {result_map[prediction]}")
    
    # Display Probabilities
    st.write("Probabilities:")
    prob_df = pd.DataFrame({
        'Outcome': ['Home Win', 'Draw', 'Away Win'],
        'Probability': probabilities
    })
    st.bar_chart(prob_df.set_index('Outcome'))
    
    # Display Recent Form Stats
    st.subheader("Team Form (Last 5 Games Avg)")
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.write(f"**{home_team}**")
        st.write(f"Goals For: {home_stats['HomeAvgGF']:.2f}")
        st.write(f"Goals Against: {home_stats['HomeAvgGA']:.2f}")
        st.write(f"Points: {home_stats['HomeAvgPoints']:.2f}")
        
    with col_b:
        st.write(f"**{away_team}**")
        st.write(f"Goals For: {away_stats['AwayAvgGF']:.2f}")
        st.write(f"Goals Against: {away_stats['AwayAvgGA']:.2f}")
        st.write(f"Points: {away_stats['AwayAvgPoints']:.2f}")

st.markdown("---")
st.markdown("*Model trained on historical match data using Random Forest Classifier.*")
