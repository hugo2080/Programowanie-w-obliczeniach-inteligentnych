import numpy as np
from keras import Sequential
from keras.layers import Dense
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

if __name__ == '__main__':
    df = pd.read_csv('dataset.csv')
    X = df.drop(columns=['label']) # pobranie cech z kolumn, bez kolumny 'label'
    Y = df['label'] # pobranie etykiet z kolumny 'label'

    # kodowanie całkowitoliczbowe: tekst ('Gres', 'Laminat', 'Tynk') -> liczby (0, 1, 2)
    label_encoder = LabelEncoder()
    y_int = label_encoder.fit_transform(Y)

    # kodowanie 1 z n (one-hot): liczby -> wektory binarne, np. [1., 0., 0.]
    onehot_encoder = OneHotEncoder(sparse_output=False)
    onehot_encoded = onehot_encoder.fit_transform(y_int.reshape(-1, 1))

    # podział na zbiór treningowy (70%) i testowy (30%)
    X_train, X_test, y_train, y_test = train_test_split(X, onehot_encoded, test_size=0.3)