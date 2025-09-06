import pandas as pd
from os import path, makedirs
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from src.utils import log

def load_data(data_path):
    log('Lendo o dataset..')
    file_extension = path.splitext(data_path)[1].lower()
    
    if file_extension == '.csv':
        data_path = pd.read_csv(data_path)
    elif file_extension == '.parquet':
        data_path = pd.read_parquet(data_path)

    data_path = data_path.dropna()

    return data_path

def encode_categorical_features(df):
    log("Codificando tipos 'object' em tipos numericos..")
    for column in df.columns:
        if df[column].dtype == 'object':
            le = LabelEncoder()
            df[column] = le.fit_transform(df[column])
    return df

def split_data(df):
    X = df.drop("label", axis=1)
    y = df["label"]
    return train_test_split(X, y, test_size=0.2, random_state=42)

def save_best_features_dataset(df, best_features, formatted_time):
    data_path = "reduced-datas"
    if not path.exists(data_path):
        log('Criando diretorio para os datasets reduzidos..')
        makedirs(data_path)
    log('Salvando o novo dataset reduzido..')
    data_file = path.join(data_path, f"dataset_reduced_{formatted_time}.csv")
    df_best_features = df[best_features]
    df_best_features.to_csv(data_file, index=False)