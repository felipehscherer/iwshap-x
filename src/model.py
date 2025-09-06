import numpy as np
import pandas as pd
import shap
import time
import random
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, recall_score, precision_score
from src.utils import log

def train_and_evaluate_model(X_train, y_train, X_test, y_test):
    log('Treinando o modelo..')
    model = XGBClassifier(eval_metric="logloss")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    f1 = f1_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    
    return model, f1, recall, precision


def calculate_feature_importance(model, X_train):
    log('Calculando a importancia das features..')
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)
    feature_importance = np.abs(shap_values).mean(axis=0)
    feature_importance_df = pd.DataFrame(
        {"feature": X_train.columns, "importance": feature_importance}
    ).sort_values(by="importance", ascending=False)
    
    return feature_importance_df


def evaluate_features_with_substitution(X_train, X_test, y_train, y_test, feature_importance_df, log_archive):
    log_archive.write('Iniciando o processo IWSHAP com seleção ponderada por SHAP..\n')

    # Substitui NaN por 0 nos valores SHAP
    feature_importance_df["importance"] = feature_importance_df["importance"].fillna(0)

    # Definição de pesos exponenciais para as features ordenadas
    alpha = 0.2  # Ajustável: quanto maior, mais rápido os pesos decaem
    indices = np.arange(len(feature_importance_df))
    shap_weights = np.exp(-alpha * indices)  # Peso decrescendo exponencialmente
    
    # Normaliza os pesos para somarem 1
    shap_weights = shap_weights / shap_weights.sum()

    best_features = []
    best_f1_score = 0
    best_recall = 0
    best_precision = 0
    best_round = 0
    discarded_features = []

    # Garante que feature_list não tenha duplicatas
    feature_list = list(dict.fromkeys(feature_importance_df["feature"].tolist()))

    for i in range(len(feature_list)):
        log_archive.write(f"Rodada: {i}\n")

        # Seleciona uma feature com base nos pesos ajustados
        available_features = [f for f in feature_list if f not in best_features]
        if not available_features:
            break
            
        available_weights = [w for f, w in zip(feature_list, shap_weights) if f not in best_features]
        if available_weights:
            available_weights = np.array(available_weights)
            available_weights = available_weights / available_weights.sum()
            next_feature = random.choices(available_features, weights=available_weights, k=1)[0]
        else:
            next_feature = random.choice(available_features)

        current_features = list(dict.fromkeys(best_features + [next_feature]))  # Remove duplicatas
        log_archive.write(f"Features atuais: \n {current_features}\n")

        # Avalia o conjunto atual de features
        X_train_selected = X_train[current_features]
        X_test_selected = X_test[current_features]

        before = time.time()

        model_selected = XGBClassifier(use_label_encoder=False, eval_metric="logloss")
        model_selected.fit(X_train_selected, y_train)
        after = time.time()
        y_pred_selected = model_selected.predict(X_test_selected)

        f1 = f1_score(y_test, y_pred_selected)
        recall = recall_score(y_test, y_pred_selected)
        precision = precision_score(y_test, y_pred_selected)
        total_time = after - before

        log_archive.write(
            f"F1 Score: {f1}, Recall: {recall}, Precision: {precision}, Tempo: {total_time} segundos\n"
        )

        if f1 > best_f1_score or f1 == 0.0:
            best_f1_score = f1
            best_precision = precision
            best_recall = recall
            best_round = i
            best_features = current_features
            best_time = total_time
            log_archive.write(f"Nova melhor F1 Score: {f1}\n com features:\n {best_features} e com o tempo de: {best_time}\n")

        # Adiciona a feature atual à lista de descartadas se não for a melhor
        if next_feature not in best_features:
            discarded_features.append(next_feature)

        # Remove duplicatas da lista de features descartadas
        discarded_features = list(dict.fromkeys(discarded_features))

        # Sorteia uma feature descartada para tentar substituições (também ponderado)
        if discarded_features and best_features:  # Verifica se há features para substituir
            discarded_indices = [feature_list.index(f) for f in discarded_features]
            discarded_weights = np.exp(-alpha * np.array(discarded_indices))
            discarded_weights = discarded_weights / discarded_weights.sum()

            random_feature = random.choices(discarded_features, weights=discarded_weights, k=1)[0]
            log_archive.write(f"Feature sorteada para substituição: {random_feature}\n")

            # Testa substituições sequenciais
            original_features = best_features.copy()  # Mantém uma cópia das features originais
            for idx in range(len(original_features)):
                # Cria uma nova lista com a substituição
                temp_features = original_features.copy()
                temp_features[idx] = random_feature
                # Remove duplicatas após a substituição
                temp_features = list(dict.fromkeys(temp_features))

                X_train_temp = X_train[temp_features]
                X_test_temp = X_test[temp_features]

                initial_time = time.time()
                
                model_temp = XGBClassifier(use_label_encoder=False, eval_metric="logloss")
                model_temp.fit(X_train_temp, y_train)
                
                finish_time = time.time()
                total_time = finish_time - initial_time
                
                y_pred_temp = model_temp.predict(X_test_temp)

                f1_temp = f1_score(y_test, y_pred_temp)

                if f1_temp > best_f1_score:
                    best_f1_score = f1_temp
                    best_features = temp_features
                    best_time = total_time
                    log_archive.write(f"Melhoria após substituição: F1 Score {f1_temp}\n com features:\n {best_features} e com o tempo de {best_time}\n")

            # Testa a adição da feature sorteada ao melhor conjunto
            temp_features = list(dict.fromkeys(best_features + [random_feature]))  # Remove duplicatas
            X_train_temp = X_train[temp_features]
            X_test_temp = X_test[temp_features]

            initial_time = time.time()
            model_temp = XGBClassifier(use_label_encoder=False, eval_metric="logloss")
            model_temp.fit(X_train_temp, y_train)
            finish_time = time.time()
            total_time = finish_time - initial_time
            y_pred_temp = model_temp.predict(X_test_temp)

            f1_temp = f1_score(y_test, y_pred_temp)

            if f1_temp > best_f1_score:
                best_f1_score = f1_temp
                best_features = temp_features
                best_time = total_time
                log_archive.write(f"Melhoria após adição: F1 Score {f1_temp}\n com features:\n {best_features}\n em tempo de {best_time} segundos\n")

    return best_features, best_f1_score, best_recall, best_precision, best_round