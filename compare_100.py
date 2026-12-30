import sys
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder

a, b = pd.read_csv("training.csv"), pd.read_csv("testing.csv")
tr, te = (a, b) if len(a) > len(b) else (b, a)
assert len(tr) == 175341 and len(te) == 82332, "wrong files"
cat = ["proto", "service", "state"]
ttl = ["sttl", "dttl", "ct_state_ttl"]

results = []
for setting in sys.argv[1:] or ["with_ttl", "without_ttl"]:
    drop = ["id", "attack_cat", "label"] + (ttl if setting == "without_ttl" else [])
    X, T = tr.drop(columns=drop), te.drop(columns=drop)
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X[cat] = enc.fit_transform(X[cat])
    T[cat] = enc.transform(T[cat])
    m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    m.fit(X, tr.label)
    false_alarms = T[(te.label == 0) & (m.predict(T) == 1)]
    sample = false_alarms.sample(100, random_state=42)
    print(setting, "features:", X.shape[1], "false alarms:", len(false_alarms))

    sv = shap.TreeExplainer(m)(sample).values[:, :, 1]
    limes = [LimeTabularExplainer(
        X.values, feature_names=list(X.columns),
        categorical_features=[X.columns.get_loc(c) for c in cat],
        random_state=s) for s in (1, 2)]
    predict = lambda z: m.predict_proba(pd.DataFrame(z, columns=X.columns))

    for i, (row_id, row) in enumerate(sample.iterrows()):
        s = set(np.argsort(-np.abs(sv[i]))[:5])
        l1, l2 = [{f for f, _ in L.explain_instance(
            row.values, predict, num_features=5).as_map()[1]} for L in limes]
        results.append({"setting": setting, "row": row_id,
                        "shap_vs_lime": len(s & l1), "lime_vs_lime": len(l1 & l2)})
        if (i + 1) % 10 == 0:
            print(" ", i + 1, "of 100 done")

r = pd.DataFrame(results)
r.to_csv("agreement_" + "_".join(r.setting.unique()) + ".csv", index=False)
print("\nShared features out of top 5 (average of 100 false alarms)")
print(r.groupby("setting")[["shap_vs_lime", "lime_vs_lime"]].mean().round(2))
