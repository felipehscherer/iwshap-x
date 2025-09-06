import argparse
from os import path

from src.data_handler import load_data, encode_categorical_features, split_data, save_best_features_dataset
from src.model import train_and_evaluate_model, calculate_feature_importance, evaluate_features_with_substitution
from src.visualization import plot_metrics, plot_shap_summary
from src.utils import create_log_directory, get_current_time_in_brazil, log
from src.config import log_activate
from datetime import datetime
import time


def main(data_path,  log_path, graphic_path, explanable, newdata_reduced):
    log('Iniciando a ferramenta IWSHAP')
    create_log_directory(log_path)
    formatted_time = get_current_time_in_brazil()
    log_file = path.join(log_path, f"Log_{formatted_time}.txt")
    
    with open(log_file, "w") as log_archive:
        df = load_data(data_path)
        initial_time = time.time()
        df = encode_categorical_features(df)
        X_train, X_test, y_train, y_test = split_data(df)
        
        model, f1, recall, precision = train_and_evaluate_model(X_train, y_train, X_test, y_test)
        log_archive.write(f"Baseline: F1-Score={f1}, Recall={recall}, Precision={precision}\n")
        
        feature_importance_df = calculate_feature_importance(model, X_train)
        best_features, best_f1_score, best_recall, best_precision, best_round = evaluate_features_with_substitution(
            X_train, X_test, y_train, y_test, feature_importance_df, log_archive
        )
        
        finish_time = time.time()
        total_time =  finish_time - initial_time
        
        plot_metrics(graphic_path, formatted_time, best_f1_score, best_recall, best_precision, best_round)
        
        if explanable:
            plot_shap_summary(X_train, best_features, y_train, graphic_path, formatted_time)
        
        if newdata_reduced:
            save_best_features_dataset(df, best_features, formatted_time)
            
        log_archive.write(f"Melhores features finais:\n {best_features}\n")
        log_archive.write(f"Melhor F1 Score: {best_f1_score}\n")
        log_archive.write(f"Tempo total de execução: {total_time}\n")
        

    log('Processo finalizado!')
    log("Melhores features finais: ", best_features)
    log("Melhor F1 Score: ", best_f1_score)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ferramenta de seleção de features IWSHAP")
    parser.add_argument("--data-path", "-data", required=True, type=str, help="Caminho para o dataset")
    parser.add_argument("--log-path", "-l", type=str, help="Caminho para o arquivo de log", default="logs")
    parser.add_argument("--log-activate", "-la", type=bool, help="Ativa ou desativa o log", default=True)
    parser.add_argument("--graphic-path", "-g", type=str, help="Caminho para os gráficos gerados", default="graphics")
    parser.add_argument("--explanable", "-x", action='store_true', help="Utilizada para definir a criação de um gráfico summary_plot com as características do melhor conjunto")
    parser.add_argument("--newdata-reduced", "-n", action='store_true', help="Utilizado para definir a criação de um novo dataset reduzido com as melhores características")

    args = parser.parse_args()

    log_activate = args.log_activate

    main(args.data_path, args.log_path, args.graphic_path, args.explanable, args.newdata_reduced)