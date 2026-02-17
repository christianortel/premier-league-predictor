import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit

def train_model():
    # Load processed data
    try:
        data = pd.read_csv("data/processed_data.csv")
    except FileNotFoundError:
        print("Processed data not found. Please run src/feature_engineering.py first.")
        return

    # Sort by Date to ensure time-based splitting if we were doing CV, 
    # but more importantly we need to split train/test by time manually.
    data['Date'] = pd.to_datetime(data['Date'])
    data = data.sort_values('Date')
    
    # Define features and target
    features = ['HomeAvgGF', 'HomeAvgGA', 'HomeAvgPoints', 
                'AwayAvgGF', 'AwayAvgGA', 'AwayAvgPoints',
                'HomeTeamCode', 'AwayTeamCode']
    target = 'Target'
    
    X = data[features]
    y = data[target]
    
    # Time-based split: Use last 20% of data for testing
    split_index = int(len(data) * 0.8)
    
    X_train = X.iloc[:split_index]
    y_train = y.iloc[:split_index]
    
    X_test = X.iloc[split_index:]
    y_test = y.iloc[split_index:]
    
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
    
    # Initialize and train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Home Win', 'Draw', 'Away Win']))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save model
    joblib.dump(model, "data/model.joblib")
    print("\nModel saved to data/model.joblib")

if __name__ == "__main__":
    train_model()
