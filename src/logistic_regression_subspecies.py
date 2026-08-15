import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from Data_subsetting import load_and_preprocess_subspecies_data

def run_pipeline(unit_filter="unit_5", output_tsv="unit_5_subspecies_damage_scored.tsv"):
    damage_data = load_and_preprocess_subspecies_data()

    if unit_filter is not None:
        damage_data = damage_data[damage_data["unit"] == unit_filter].copy()

    # Preprocessing features
    damage_data["log10_nreads"] = np.log10(damage_data["nreads"].clip(lower=1))
    damage_data["log10_nalign"] = np.log10(damage_data["nalign"].clip(lower=1))
    damage_data["A_pct"] = 100.0 * damage_data["A"]
    damage_data["c_pct"] = 100.0 * damage_data["c"]

    FEATURES = [
        "A_pct", "Zfit", "c_pct", "q", "phi",
        "log10_nreads", "log10_nalign",
        "mean_rlen", "var_rlen", "mean_gc", "var_gc"
    ]
    X_all = damage_data[FEATURES]

    # Pseudo-labeling masks
    MIN_READS = 100
    mask_base = damage_data["nreads"] >= MIN_READS
    
    # Ancient-like regime
    mask_pos = (
        ((damage_data["A_pct"] > 2.0) & (damage_data["Zfit"] > 3.0) & (damage_data["nreads"] >= 100)) |
        ((damage_data["A_pct"] > 1.0) & (damage_data["Zfit"] > 2.0) & (damage_data["nreads"] >= 1000))
    )
    
    # Modern-like regime (empirical 75th percentile)
    mask_neg = (
        (damage_data["A_pct"] <= 0.6) & (damage_data["Zfit"] <= 1.0) & (damage_data["nreads"] >= 100)
    )

    train_mask = mask_pos | mask_neg
    X_train = X_all.loc[train_mask].copy()
    y_train = np.where(mask_pos[train_mask], 1, 0)

    # Pipeline setup
    def make_model(C: float):
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l2",
                C=C,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=5000
            ))
        ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    C_grid = [0.01, 0.1, 1.0, 10.0]

    best = None
    for C in C_grid:
        model = make_model(C)
        proba_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(y_train, proba_cv)
        ap = average_precision_score(y_train, proba_cv)
        brier = brier_score_loss(y_train, proba_cv)

        score = (auc, -brier)
        if best is None or score > best[0]:
            best = (score, C, auc, ap, brier)

    best_C = best[1]
    final_model = make_model(best_C)
    final_model.fit(X_train, y_train)

    damage_data["P_ancient"] = final_model.predict_proba(X_all)[:, 1]
    damage_data["ancient_call"] = pd.cut(
        damage_data["P_ancient"],
        bins=[-np.inf, 0.33, 0.67, np.inf],
        labels=["modern/low-signal", "inconclusive", "ancient-like"]
    )

    damage_data["pseudo_label"] = np.nan
    damage_data.loc[mask_pos, "pseudo_label"] = 1
    damage_data.loc[mask_neg, "pseudo_label"] = 0

    damage_data.to_csv(output_tsv, sep="\t", index=False)
    print(f"Scored output saved to {output_tsv}")

if __name__ == "__main__":
    run_pipeline()
