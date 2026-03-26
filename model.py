import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv("fsswdataset.csv")

# =========================
# 2. CLEAN COLUMN NAMES
# =========================
df.columns = df.columns.str.strip()
df.columns = df.columns.str.lower()
df.columns = df.columns.str.replace(" ", "_")
df.columns = df.columns.str.replace("-", "_")

print("✅ Columns in dataset:", df.columns)

# =========================
# 3. DEFINE INPUT & OUTPUT
# =========================
X = df[['joint_type', 'metal_1', 'metal_2', 'thickness', 'property', 'value']]
y = df[['speed', 'dt', 'pr']]

# =========================
# 4. PREPROCESSING
# =========================
categorical_cols = ['joint_type', 'metal_1', 'metal_2', 'property']
numeric_cols = ['thickness', 'value']

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
    ('num', 'passthrough', numeric_cols)
])

# =========================
# 5. MODEL PIPELINE
# =========================
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=150,
        random_state=42
    ))
])

# =========================
# 6. TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 7. TRAIN MODEL
# =========================
model.fit(X_train, y_train)

# =========================
# 8. EVALUATE MODEL
# =========================
y_pred = model.predict(X_test)

print("\n📊 Model Performance:")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# =========================
# 9. SAVE MODEL
# =========================
joblib.dump(model, "model.pkl")

print("\n✅ Model trained and saved as model.pkl")

# =========================
# 10. TEST WITH SAMPLE INPUT
# =========================
sample = pd.DataFrame({
    'joint_type': ['similar'],
    'metal_1': ['aluminium'],
    'metal_2': ['copper'],
    'thickness': [1.6],
    'property': ['lap_shear_strength'],
    'value': [5.5]
})

prediction = model.predict(sample)

print("\n🔮 Sample Prediction:")
print("Speed:", prediction[0][0])
print("DT:", prediction[0][1])
print("PR:", prediction[0][2])