#импорт

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("dataset/ai4i2020.csv")

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

print(f'Размер датасета: {df.shape}')
print('')
print(f'Типы признаков:\n{df.dtypes}')
print('')
print('Количество пропусков:')
print(f'{df.isnull().sum()}')
print('')
print('Распределение целевой переменной (процент числа поломок)')
failure_rate = df['Machine failure'].mean() * 100
print(f'Поломки: {failure_rate}% ({(df['Machine failure'].sum())} из {df.shape[0]})')
print('')
print('Таблица:')
print(df.head())
print('Колонки UDI и ProductID показывают ID устройства, они не нужны, их удаляем.\n'
      'Первая буква в ProductID совпадает с Type (состояние машины), а цифры - уникальный номер устройства')
df = df.drop(columns=['UDI', 'Product ID'])
print('')
print(f'Теперь единственный категориальный признак - Type. Закодируем его OneHot')
print('')
# Создаст три колонки: Type_L, Type_M, Type_H (0 или 1)
df = pd.get_dummies(df, columns=['Type'], dtype=int)
print(f'Колонки TWF, HDF, PWF, OSF, RNF характеризуют тип поломки.\nДля обучения они очевидно не нужны (иначе модель будет иметь признак, указывающий на то, есть поломка или нет), а предсказываем только Machine Failure')
columns_to_drop = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
df = df.drop(columns=columns_to_drop)

X = df.drop(columns = ['Machine failure'])
y = df['Machine failure']
print('')
print("Признаки для модели:")
print(X.columns.tolist())
print('')
print('Посмотрим статистиски распределений, чтобы понять, какие из числовых признаков масштабировать.')
print(X.describe())
print('')
print('Видно, что надо нормализовать Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]\nНормализовать будем отдельно train/test, иначе будет утечка данных.')
columns_to_scale=['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']

ct = ColumnTransformer([
    ('scaler', StandardScaler(), columns_to_scale)
], remainder='passthrough')

print('')
print('Разделим выборку на train/test, потому обучим StandardScaler на train и трансформируем обе выборки')
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

X_train_scaled = ct.fit_transform(X_train)
X_test_scaled = ct.transform(X_test)

print('')
print(f"Форма обучающей выборки: {X_train_scaled.shape}")
print(f"Форма тестовой выборки: {X_test_scaled.shape}")
print('')
print('Предобработка данных закончена.')
