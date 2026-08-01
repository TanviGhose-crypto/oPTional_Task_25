import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("Employee_Attrition_Dataset.csv")

# Selected Features
df = df[[
    "Age",
    "BusinessTravel",
    "Department",
    "Education",
    "Gender",
    "JobRole",
    "MonthlyIncome",
    "OverTime",
    "TotalWorkingYears",
    "YearsAtCompany",
    "Attrition"
]]

# Encode categorical columns
encoders = {}

categorical_columns = [
    "BusinessTravel",
    "Department",
    "Gender",
    "JobRole",
    "OverTime",
    "Attrition"
]

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# Features & Target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy :", accuracy_score(y_test, pred))

joblib.dump(model, "best_model.pkl")
joblib.dump(encoders, "label_encoders.pkl")
joblib.dump(X.columns.tolist(), "columns.pkl")

print("Files Saved Successfully")