import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_recall_curve, roc_curve, brier_score_loss, recall_score, make_scorer


data = pd.read_csv('metabolomics_data.csv')  
X = data.drop(columns=['Label'])
y = data['Label']


models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "LightGBM": LGBMClassifier(n_estimators=100, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=42)
}


kf = KFold(n_splits=10, shuffle=True, random_state=42)
results = {}
for name, model in models.items():
    auc_scores = cross_val_score(model, X, y, cv=kf, scoring='roc_auc')
    acc_scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')
    f1_scores = cross_val_score(model, X, y, cv=kf, scoring='f1')
    sens_scores = cross_val_score(model, X, y, cv=kf, scoring=make_scorer(recall_score))
    spec_scores = cross_val_score(model, X, y, cv=kf, scoring=make_scorer(recall_score, pos_label=0))
    brier_scores = cross_val_score(model, X, y, cv=kf, scoring=make_scorer(brier_score_loss))
    
    results[name] = {
        "AUC": f"{np.mean(auc_scores):.3f} ± {np.std(auc_scores):.3f}",
        "Accuracy": f"{np.mean(acc_scores):.3f} ± {np.std(acc_scores):.3f}",
        "F1": f"{np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}",
        "Sensitivity": f"{np.mean(sens_scores):.3f} ± {np.std(sens_scores):.3f}",
        "Specificity": f"{np.mean(spec_scores):.3f} ± {np.std(spec_scores):.3f}",
        "Brier": f"{np.mean(brier_scores):.3f} ± {np.std(brier_scores):.3f}"
    }
    
    print(f"{name} - AUC: {np.mean(auc_scores):.3f} ± {np.std(auc_scores):.3f}, "
          f"Accuracy: {np.mean(acc_scores):.3f} ± {np.std(acc_scores):.3f}, "
          f"F1 Score: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}, "
          f"Sensitivity: {np.mean(sens_scores):.3f} ± {np.std(sens_scores):.3f}, "
          f"Specificity: {np.mean(spec_scores):.3f} ± {np.std(spec_scores):.3f}, "
          f"Brier Score: {np.mean(brier_scores):.3f} ± {np.std(brier_scores):.3f}")


results_df = pd.DataFrame(results).T
print(results_df)


best_model = models["LightGBM"]
best_model.fit(X, y)
explainer = shap.TreeExplainer(best_model, X)
shap_values = explainer(X)


shap.summary_plot(shap_values, X)
