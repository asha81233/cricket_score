# ipl_score_prediction.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ======================
# 1. Load Dataset
# ======================
data = pd.read_csv(r"C:\Users\ADMIN\Desktop\ML project\IPLScorePredictor-main\ipl_data.csv")

# ======================
# 2. Drop unnecessary columns
# ======================
data = data.drop([
    'mid', 'date', 'venue', 'batsman', 'bowler', 'striker', 'non-striker'
], axis=1)

# ======================
# 3. Encode categorical columns
# ======================
le = LabelEncoder()

data['bat_team'] = le.fit_transform(data['bat_team'])
data['bowl_team'] = le.fit_transform(data['bowl_team'])

# ======================
# 4. Define X and y
# ======================
X = data.drop('total', axis=1)
y = data['total']

# ======================
# 5. Train-Test Split
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================
# 6. Train Model
# ======================
model = LinearRegression()
model.fit(X_train, y_train)

# ======================
# 7. Model Evaluation
# ======================
y_pred = model.predict(X_test)

print("Model Evaluation")
print("----------------")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# ======================
# 8. Prediction Function
# ======================
def predict_score():
    print("\nEnter Match Details:")

    bat_team = int(input("Batting team (encoded number): "))
    bowl_team = int(input("Bowling team (encoded number): "))
    runs = int(input("Current runs: "))
    wickets = int(input("Wickets fallen: "))
    overs = float(input("Overs completed: "))
    runs_last_5 = int(input("Runs in last 5 overs: "))
    wickets_last_5 = int(input("Wickets in last 5 overs: "))

    input_data = np.array([[bat_team, bowl_team, runs, wickets, overs,
                            runs_last_5, wickets_last_5]])

    prediction = model.predict(input_data)

    print("\nPredicted Final Score:", int(prediction[0]))

# ======================
# 9. Run Prediction
# ======================
predict_score()
