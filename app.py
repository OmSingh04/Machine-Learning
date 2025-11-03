from flask import Flask, render_template_string, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pickle, os

app = Flask(__name__)

# --- Train model if not exists ---
if not os.path.exists("model.pkl"):
    print("⚙ Training model for the first time...")
    df = pd.read_csv("datasetkg.csv")
    features = ["gender", "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService"]
    df = df[features + ["Churn"]]
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)

    for col in ["gender", "Contract", "InternetService", "Churn"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    pickle.dump((model, acc), open("model.pkl", "wb"))
    print(f"✅ Model trained | Accuracy: {round(acc*100,2)}%")

model, model_accuracy = pickle.load(open("model.pkl", "rb"))

# --- HTML Template ---
html = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Churn Predictor | AI Dashboard</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    body {
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at top left, #0f2027, #203a43, #2c5364);
      color: #eee;
      margin: 0;
      padding: 0;
    }
    header {
      background: rgba(0,0,0,0.6);
      color: #00e5ff;
      padding: 20px 0;
      text-align: center;
      font-size: 2em;
      font-weight: 700;
      letter-spacing: 1.5px;
      text-shadow: 0 0 10px #00e5ff;
      border-bottom: 1px solid rgba(255,255,255,0.1);
    }
    .container {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      align-items: flex-start;
      padding: 40px;
      gap: 30px;
    }
    .card {
      background: rgba(255,255,255,0.08);
      backdrop-filter: blur(15px);
      border-radius: 16px;
      box-shadow: 0 8px 32px rgba(0,0,0,0.3);
      padding: 30px;
      width: 400px;
      transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .card:hover {
      transform: translateY(-5px);
      box-shadow: 0 12px 40px rgba(0,0,0,0.6);
    }
    h2 {
      text-align: center;
      color: #00e5ff;
      margin-bottom: 20px;
    }
    label {
      font-weight: 600;
      color: #cfd8dc;
      display: block;
      margin-top: 15px;
    }
    input, select {
      width: 100%;
      padding: 10px;
      margin-top: 6px;
      border: none;
      border-radius: 8px;
      background: rgba(255,255,255,0.1);
      color: white;
      font-size: 15px;
      outline: none;
    }
    input::placeholder {
      color: #aaa;
    }
    select option {
      background: #263238;
    }
    button {
      width: 100%;
      padding: 12px;
      margin-top: 25px;
      border: none;
      border-radius: 8px;
      background: linear-gradient(135deg, #00e5ff, #7c4dff);
      color: white;
      font-size: 16px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.3s ease, transform 0.2s;
    }
    button:hover {
      transform: scale(1.03);
      background: linear-gradient(135deg, #7c4dff, #00e5ff);
    }
    .result-card {
      text-align: center;
      color: white;
    }
    .stay {
      background: rgba(0,255,100,0.2);
      color: #00ff95;
      padding: 15px;
      border-radius: 12px;
      margin-top: 20px;
      font-weight: 600;
      font-size: 1.2em;
      text-shadow: 0 0 8px #00ff95;
    }
    .churn {
      background: rgba(255,70,70,0.2);
      color: #ff6b6b;
      padding: 15px;
      border-radius: 12px;
      margin-top: 20px;
      font-weight: 600;
      font-size: 1.2em;
      text-shadow: 0 0 8px #ff6b6b;
    }
    .accuracy {
      margin-top: 20px;
      color: #b0bec5;
      font-size: 14px;
      text-align: center;
    }
    footer {
      text-align: center;
      padding: 20px;
      color: #90a4ae;
      font-size: 14px;
      background: rgba(0,0,0,0.5);
      border-top: 1px solid rgba(255,255,255,0.1);
    }
  </style>
</head>
<body>
  <header>🚀 AI Telecom Churn Predictor</header>

  <div class="container">
    <div class="card">
      <h2>Customer Input</h2>
      <form method="POST">
        <label>Gender</label>
        <select name="gender" required>
          <option>Male</option>
          <option>Female</option>
        </select>

        <label>Senior Citizen</label>
        <select name="SeniorCitizen" required>
          <option value="0">No</option>
          <option value="1">Yes</option>
        </select>

        <label>Tenure (months)</label>
        <input type="number" name="tenure" placeholder="e.g. 24" required>

        <label>Monthly Charges ($)</label>
        <input type="number" step="0.1" name="MonthlyCharges" placeholder="e.g. 75.5" required>

        <label>Total Charges ($)</label>
        <input type="number" step="0.1" name="TotalCharges" placeholder="e.g. 1500" required>

        <label>Contract Type</label>
        <select name="Contract" required>
          <option>Month-to-month</option>
          <option>One year</option>
          <option>Two year</option>
        </select>

        <label>Internet Service</label>
        <select name="InternetService" required>
          <option>DSL</option>
          <option>Fiber optic</option>
          <option>None</option>
        </select>

        <button type="submit">💡 Predict Now</button>
      </form>
    </div>

    {% if result %}
    <div class="card result-card">
      <h2>Result</h2>
      <div class="{{'stay' if 'stay' in result else 'churn'}}">{{ result }}</div>
      <div class="accuracy">Model Accuracy: <b>{{ accuracy }}%</b></div>
    </div>
    {% endif %}
  </div>

  <footer>⚡ Powered by Flask + Decision Tree | Design by Mukul 2025</footer>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        data = pd.DataFrame([{
            "gender": request.form["gender"],
            "SeniorCitizen": int(request.form["SeniorCitizen"]),
            "tenure": float(request.form["tenure"]),
            "MonthlyCharges": float(request.form["MonthlyCharges"]),
            "TotalCharges": float(request.form["TotalCharges"]),
            "Contract": request.form["Contract"],
            "InternetService": request.form["InternetService"]
        }])

        for col in ["gender", "Contract", "InternetService"]:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col])

        pred = model.predict(data)[0]
        result = "🟢 Customer will stay" if pred == 0 else "🔴 Customer likely to churn"

    return render_template_string(html, result=result, accuracy=round(model_accuracy * 100, 2))

if __name__ == "__main__":
    app.run(debug=True)