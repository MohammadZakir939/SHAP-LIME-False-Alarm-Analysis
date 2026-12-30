import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save images, no popup windows
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load (the bigger file is the training set)
a = pd.read_csv(r"C:\Users\ADMIN\Downloads\training.csv")
b = pd.read_csv(r"C:\Users\ADMIN\Downloads\testing.csv")
tr, te = (a, b) if len(a) > len(b) else (b, a)
assert len(tr) == 175341 and len(te) == 82332, "wrong files"

# 2. Prepare
drop = ["id", "attack_cat", "label", "sttl", "dttl", "ct_state_ttl"]
X, T = tr.drop(columns=drop), te.drop(columns=drop)
print("Features:", X.shape[1])
cat = ["proto", "service", "state"]
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X[cat] = enc.fit_transform(X[cat])
T[cat] = enc.transform(T[cat])

# 3. Train and evaluate
m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
m.fit(X, tr.label)
p = m.predict(T)
print(confusion_matrix(te.label, p))
print(classification_report(te.label, p, digits=3))

# 4. SHAP: overall feature importance
print("Running SHAP (can take several minutes)...")
ex = shap.TreeExplainer(m)
sv = ex(T.sample(200, random_state=42))
shap.plots.bar(sv[:, :, 1], max_display=15, show=False)
plt.savefig("no_ttl_shap_global.png", bbox_inches="tight", dpi=200)
plt.close()

# 5. Pick one false alarm (normal traffic flagged as attack)
fp = T[(te.label == 0) & (p == 1)].iloc[:1]
print("False alarm row:", fp.index[0])

# 6. SHAP on that false alarm
shap.plots.waterfall(ex(fp)[0, :, 1], show=False)
plt.savefig("no_ttl_shap_false_positive.png", bbox_inches="tight", dpi=200)
plt.close()

# 7. LIME on the same false alarm
lime = LimeTabularExplainer(
    X.values, feature_names=list(X.columns), class_names=["Normal", "Attack"],
    categorical_features=[X.columns.get_loc(c) for c in cat], random_state=42)
exp = lime.explain_instance(
    fp.values[0], lambda a: m.predict_proba(pd.DataFrame(a, columns=X.columns)),
    num_features=10)
exp.as_pyplot_figure()
plt.savefig("no_ttl_lime_false_positive.png", bbox_inches="tight", dpi=200)
print("Done. 3 images saved.")
