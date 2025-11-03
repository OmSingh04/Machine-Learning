from flask import Flask, render_template_string, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pickle, os

app = Flask(__name__)


# === TRAIN MODEL ONCE ===
if not os.path.exists("model.pkl"):
    print("⚙ Training model...")
    df = pd.read_csv("churn.csv")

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
    print("✅ Model trained and saved as model.pkl")

model, model_accuracy = pickle.load(open("model.pkl", "rb"))

# === FRONTEND HTML ===
html = """
<!DOCTYPE html>
<html>
<head>
<title>Customer Churn Predictor</title>
<style>
    body {
        font-family: 'Segoe UI', sans-serif;
        background: linear-gradient(to right, #74ebd5, #ACB6E5);
        text-align: center;
        padding-top: 30px;
    }
    h2 {
        color: #333;
        font-size: 26px;
        margin-bottom: 20px;
    }
    form {
        background: white;
        width: 450px;
        margin: auto;
        padding: 25px 30px;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        text-align: left;
    }
    label {
        font-weight: 600;
        color: #333;
        display: block;
        margin-top: 10px;
    }
    input, select {
        width: 100%;
        padding: 8px;
        margin-top: 5px;
        border-radius: 6px;
        border: 1px solid #ccc;
    }
    button {
        margin-top: 20px;
        width: 100%;
        background: #007bff;
        color: white;
        font-size: 16px;
        border: none;
        border-radius: 6px;
        padding: 10px;
        cursor: pointer;
        font-weight: bold;
    }
    button:hover {
        background: #0056b3;
    }
    .result {
        margin-top: 30px;
        font-size: 22px;
        font-weight: bold;
        padding: 15px;
        width: 450px;
        margin-left: auto;
        margin-right: auto;
        border-radius: 10px;
    }
    .stay { background: #d4edda; color: #155724; }
    .churn { background: #f8d7da; color: #721c24; }
    .accuracy {
        font-size: 18px;
        color: #333;
        margin-top: 10px;
    }
</style>
</head>
<body>
    <h2>📊 Telecom Customer Churn Prediction</h2>
    <form method="POST">
        <label>Gender:</label>
        <select name="gender" required>
            <option>Male</option>
            <option>Female</option>
        </select>

        <label>Senior Citizen (1 = Yes, 0 = No):</label>
        <select name="SeniorCitizen" required>
            <option value="0">0 - No</option>
            <option value="1">1 - Yes</option>
        </select>

        <label>Tenure (months with company):</label>
        <input type="number" name="tenure" placeholder="e.g. 12" required>

        <label>Monthly Charges (in $):</label>
        <input type="number" step="0.1" name="MonthlyCharges" placeholder="e.g. 70.5" required>

        <label>Total Charges (in $):</label>
        <input type="number" step="0.1" name="TotalCharges" placeholder="e.g. 800.0" required>

        <label>Contract Type:</label>
        <select name="Contract" required>
            <option>Month-to-month</option>
            <option>One year</option>
            <option>Two year</option>
        </select>

        <label>Internet Service Type:</label>
        <select name="InternetService" required>
            <option>DSL</option>
            <option>Fiber optic</option>
            <option>None</option>
        </select>

        <button type="submit">🔍 Predict Churn</button>
    </form>

    {% if result %}
        <div class="result {{'stay' if 'stay' in result else 'churn'}}">
            {{ result }}
        </div>
        <div class="accuracy">Model Accuracy: <b>{{ accuracy }}%</b></div>
    {% endif %}
</body>
</html>
"""

# === ROUTE ===
@app.route("/", methods=["GET", "POST"])
def home():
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

        prediction = model.predict(data)[0]
        result = "🟢 Customer will stay" if prediction == 0 else "🔴 Customer likely to churn"

    return render_template_string(html, result=result, accuracy=round(model_accuracy * 100, 2))

if __name__ == "__main__":
    app.run(debug=True)