# ⚽ Premier League Match Predictor

A machine learning application that predicts the outcome of English Premier League soccer matches based on historical team form.

Built with **Python**, **Scikit-learn**, and **Streamlit**.

## 🚀 Features

*   **Machine Learning Model:** Uses a Random Forest Classifier trained on historical match data.
*   **Feature Engineering:** Calculates rolling averages for Goals Scored, Goals Conceded, and Team Form.
*   **Interactive Dashboard:** Streamlit app allows users to select any two teams and get a Win/Draw/Loss probability.

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/premier-league-predictor.git
    cd premier-league-predictor
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## 📊 Usage

1.  **Generate Data & Model:**
    ```bash
    python src/data_loader.py
    python -m src.feature_engineering
    python src/model.py
    ```

2.  **Run Dashboard:**
    ```bash
    streamlit run app.py
    ```
