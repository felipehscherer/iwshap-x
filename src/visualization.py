import matplotlib.pyplot as plt
from os import path, makedirs
import shap
from xgboost import XGBClassifier

def plot_metrics(graphic_path, formatted_time, best_f1_score, best_recall, best_precision, best_round):
    if not path.exists(graphic_path):
        makedirs(graphic_path)

    metrics = ['F1 Score', 'Recall', 'Precision']
    scores = [best_f1_score, best_recall, best_precision]  
    scores_percent = [score * 100 for score in scores]

    plt.figure(figsize=(10, 6))
    plt.bar(metrics, scores_percent, color=['purple', 'blue', 'red'])
    plt.xlabel('Metrics', fontsize=14)
    plt.ylabel('Scores (%)', fontsize=14)
    plt.title(f'Best F1 Score, Recall, and Precision in round: {best_round}', fontsize=16)
    plt.ylim(0, 100)  

    for index, value in enumerate(scores_percent):
        plt.text(index, value / 2, f'{value:.1f}%', ha='center', va='center', color='white', fontsize=12, fontweight='bold')

    plot_path = path.join(graphic_path, f"graphic_metrics_{formatted_time}.png")
    plt.savefig(plot_path)
    plt.close()


def plot_shap_summary(X_train, best_features, y_train, graphic_path, formatted_time):
    X_train_selected = X_train[best_features]

    model_explanable = XGBClassifier(eval_metric="logloss")
    model_explanable.fit(X_train_selected, y_train)

    explainer = shap.TreeExplainer(model_explanable)
    shap_values = explainer.shap_values(X_train_selected)

    plt.figure()
    shap.summary_plot(shap_values, X_train_selected)
    plt.title("SHAP Summary plot of the best set")
    plot_path = path.join(graphic_path, f"graphic_summary_plot_{formatted_time}.png")
    plt.savefig(plot_path)
    plt.close()