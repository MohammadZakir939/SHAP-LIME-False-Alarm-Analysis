
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix

# =====================================
# 1. LOAD DATASETS
# =====================================

folder = r"C:\Users\ADMIN\Downloads"

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

train_path = os.path.join(BASE_DIR, "training.csv")
test_path = os.path.join(BASE_DIR, "testing.csv")

if not os.path.exists(train_path):
    raise FileNotFoundError(f"Training file not found: {train_path}")

if not os.path.exists(test_path):
    raise FileNotFoundError(f"Testing file not found: {test_path}")

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

print("Training shape:", train.shape)
print("Testing shape:", test.shape)

# =====================================
# 2. PREPROCESS DATA
# =====================================

if "label" not in train.columns or "label" not in test.columns:
    raise ValueError("Both CSV files must contain a 'label' column.")

def convert_labels(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)

    values = series.astype(str).str.strip().str.lower()

    mapping = {
        "normal": 0,
        "benign": 0,
        "0": 0,
        "attack": 1,
        "malicious": 1,
        "1": 1
    }

    result = values.map(mapping)

    if result.isna().any():
        raise ValueError(
            "Unknown label values: " +
            str(values[result.isna()].unique())
        )

    return result.astype(int)

y_train = convert_labels(train["label"])
y_test = convert_labels(test["label"])

# Remove unnecessary columns
drop_columns = ["id", "attack_cat", "label"]

X_train = train.drop(
    columns=drop_columns,
    errors="ignore"
)

X_test = test.drop(
    columns=drop_columns,
    errors="ignore"
)

# Make training and testing columns consistent
X_test = X_test.reindex(columns=X_train.columns)

# Identify categorical and numerical columns
cat_cols = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

num_cols = [
    col for col in X_train.columns
    if col not in cat_cols
]

# Process numerical columns
num_imputer = SimpleImputer(strategy="median")

X_train[num_cols] = num_imputer.fit_transform(
    X_train[num_cols]
)

X_test[num_cols] = num_imputer.transform(
    X_test[num_cols]
)

# Process categorical columns
if cat_cols:
    cat_imputer = SimpleImputer(strategy="most_frequent")

    X_train[cat_cols] = cat_imputer.fit_transform(
        X_train[cat_cols]
    )

    X_test[cat_cols] = cat_imputer.transform(
        X_test[cat_cols]
    )

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    X_train[cat_cols] = encoder.fit_transform(
        X_train[cat_cols]
    )

    X_test[cat_cols] = encoder.transform(
        X_test[cat_cols]
    )

X_train = X_train.astype(float)
X_test = X_test.astype(float)

print("Preprocessing completed.")

# =====================================
# 3. TRAIN AND EVALUATE MODEL
# =====================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# =====================================
# 4. SHAP GLOBAL FEATURE IMPORTANCE
# =====================================

print("\nRunning SHAP analysis...")

explainer = shap.TreeExplainer(model)

sample = X_test.sample(
    min(200, len(X_test)),
    random_state=42
)

shap_values = explainer(sample)

# Handle different SHAP output formats
if shap_values.values.ndim == 3:
    shap_attack = shap_values[:, :, 1]
else:
    shap_attack = shap_values

shap.plots.bar(
    shap_attack,
    max_display=15,
    show=False
)

plt.savefig(
    "shap_global.png",
    bbox_inches="tight",
    dpi=200
)

plt.close()

# =====================================
# 5. FIND ONE FALSE POSITIVE
# =====================================

false_positive_mask = (
    (y_test.to_numpy() == 0) &
    (predictions == 1)
)

false_positives = X_test.loc[false_positive_mask]

if len(false_positives) == 0:
    print("No false positives found.")

else:

    fp = false_positives.iloc[[0]]

    print("\nFalse alarm row:")
    print(fp)

    # =====================================
    # 6. SHAP WATERFALL EXPLANATION
    # =====================================

    fp_shap = explainer(fp)

    if fp_shap.values.ndim == 3:
        fp_shap = fp_shap[:, :, 1]

    shap.plots.waterfall(
        fp_shap[0],
        show=False
    )

    plt.savefig(
        "shap_false_positive.png",
        bbox_inches="tight",
        dpi=200
    )

    plt.close()

    # =====================================
    # 7. LIME EXPLANATION
    # =====================================

    print("\nRunning LIME explanation...")

    categorical_indices = [
        X_train.columns.get_loc(col)
        for col in cat_cols
    ]

    lime_explainer = LimeTabularExplainer(
        training_data=X_train.to_numpy(),
        feature_names=list(X_train.columns),
        class_names=["Normal", "Attack"],
        categorical_features=categorical_indices,
        mode="classification",
        random_state=42
    )

    lime_exp = lime_explainer.explain_instance(
        fp.iloc[0].to_numpy(),
        lambda data: model.predict_proba(
            pd.DataFrame(data, columns=X_train.columns)
        ),
        num_features=10
    )

    lime_exp.as_pyplot_figure()

    plt.savefig(
        "lime_false_positive.png",
        bbox_inches="tight",
        dpi=200
    )

    plt.close()

# =====================================
# 8. FINISHED
# =====================================

print("\n================================")
print("Experiment completed successfully!")
print("================================")
print("Generated files:")

for filename in [
    "shap_global.png",
    "shap_false_positive.png",
    "lime_false_positive.png"
]:
    if os.path.exists(filename):
        print(filename)

