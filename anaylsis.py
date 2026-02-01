import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# ---------------- LOAD DATA ----------------
data = pd.read_csv("players.csv")

print("Dataset Loaded Successfully\n")
print(data)

# ---------------- BATTING MODEL ----------------
batting_data = data[data["Runs"] > 0]

X_bat = batting_data[["Matches", "Balls", "StrikeRate", "Average"]]
y_bat = batting_data["Runs"]

scaler_bat = StandardScaler()
X_bat_scaled = scaler_bat.fit_transform(X_bat)

bat_model = LinearRegression()
bat_model.fit(X_bat_scaled, y_bat)

# Predict runs
new_batsman = [[200, 4000, 130, 35]]
new_batsman_scaled = scaler_bat.transform(new_batsman)
predicted_runs = bat_model.predict(new_batsman_scaled)

print("\n🔮 Predicted Runs for New Batsman:", int(predicted_runs[0]))

# ---------------- BOWLING MODEL ----------------
bowling_data = data[data["Wickets"] > 0]

X_bowl = bowling_data[["Matches", "Overs", "Economy"]]
y_bowl = bowling_data["Wickets"]

scaler_bowl = StandardScaler()
X_bowl_scaled = scaler_bowl.fit_transform(X_bowl)

bowl_model = LinearRegression()
bowl_model.fit(X_bowl_scaled, y_bowl)

# Predict wickets
new_bowler = [[150, 500, 6.5]]
new_bowler_scaled = scaler_bowl.transform(new_bowler)
predicted_wickets = bowl_model.predict(new_bowler_scaled)

print("🔮 Predicted Wickets for New Bowler:", int(predicted_wickets[0]))

# ---------------- VISUALIZATIONS ----------------

# Runs Scored
runs_sorted = data.sort_values("Runs")
plt.figure(figsize=(10, 6))
plt.barh(runs_sorted["Player"], runs_sorted["Runs"])
plt.title("Runs Scored by Players")
plt.xlabel("Runs")
plt.ylabel("Players")
plt.grid(axis="x")
plt.tight_layout()
plt.show()

# Wickets Taken
wickets_sorted = data.sort_values("Wickets")
plt.figure(figsize=(10, 6))
plt.barh(wickets_sorted["Player"], wickets_sorted["Wickets"])
plt.title("Wickets Taken by Players")
plt.xlabel("Wickets")
plt.ylabel("Players")
plt.grid(axis="x")
plt.tight_layout()
plt.show()

# Strike Rate Comparison
sr_sorted = data.sort_values("StrikeRate")
plt.figure(figsize=(10, 6))
plt.barh(sr_sorted["Player"], sr_sorted["StrikeRate"])
plt.title("Strike Rate Comparison")
plt.xlabel("Strike Rate")
plt.ylabel("Players")
plt.grid(axis="x")
plt.tight_layout()
plt.show()
# ---------- BATSMAN PREDICTION COMPARISON ----------
batting_data = batting_data.copy()

# Predict runs for existing players
batting_data["PredictedRuns"] = bat_model.predict(
    scaler_bat.transform(X_bat)
)

# Sort for better visualization
batting_data = batting_data.sort_values("Runs")

plt.figure(figsize=(12, 6))
plt.barh(batting_data["Player"], batting_data["Runs"])
plt.barh(batting_data["Player"], batting_data["PredictedRuns"])
plt.xlabel("Runs")
plt.ylabel("Player")
plt.title("Actual vs Predicted Runs (Batting Performance)")
plt.legend(["Actual Runs", "Predicted Runs"])
plt.grid(axis="x")
plt.tight_layout()
plt.show()
# ---------- BOWLER PREDICTION COMPARISON ----------
bowling_data = bowling_data.copy()

# Predict wickets for existing players
bowling_data["PredictedWickets"] = bowl_model.predict(
    scaler_bowl.transform(X_bowl)
)

# Sort for better visualization
bowling_data = bowling_data.sort_values("Wickets")

plt.figure(figsize=(12, 6))
plt.barh(bowling_data["Player"], bowling_data["Wickets"])
plt.barh(bowling_data["Player"], bowling_data["PredictedWickets"])
plt.xlabel("Wickets")
plt.ylabel("Player")
plt.title("Actual vs Predicted Wickets (Bowling Performance)")
plt.legend(["Actual Wickets", "Predicted Wickets"])
plt.grid(axis="x")
plt.tight_layout()
plt.show()
