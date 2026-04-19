#импорт

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, recall_score, precision_score, f1_score, precision_recall_curve, auc
from sklearn.calibration import CalibratedClassifierCV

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
print('Разделим выборку на train/test (80/20) со стратификацией, потом обучим StandardScaler на train и трансформируем обе выборки')
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

X_train_scaled = ct.fit_transform(X_train)
X_test_scaled = ct.transform(X_test)

print('')
print(f"Форма обучающей выборки: {X_train_scaled.shape}")
print(f"Форма тестовой выборки: {X_test_scaled.shape}")
print('')
print('Предобработка данных закончена.')
print('')
print('Приступим к обучению. Используем две модели: XGBoost и RandomForest. В архитектуре обеих учитываем дисбаланс классов.')

xgb = XGBClassifier(
    random_state=42,
    scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1]),
    eval_metric='logloss',
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1
)

# Random Forest с настраиваемыми параметрами
rf = RandomForestClassifier(
    random_state=42,
    class_weight='balanced',
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    bootstrap=True
)

xgb.fit(X_train_scaled, y_train)
rf.fit(X_train_scaled, y_train)

xgb_proba = xgb.predict_proba(X_test_scaled)[:, 1]
rf_proba = rf.predict_proba(X_test_scaled)[:, 1]

print('')
print('Модели обучены, построены векторы вероятностей поломок для X_test')

def print_metrics(name, y_true, y_proba, threshold = 0.5):
    y_pred = (y_proba >= threshold).astype(int)
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)
    print(f"\n{name}:")
    print(f"Recall: {recall_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"F1-score: {f1_score(y_true, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_true, y_proba):.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

print('')
print('Основные метрики для моделей:')
print('')
print_metrics("XGBoost", y_test, xgb_proba)
print_metrics("Random Forest", y_test, rf_proba)
print('')
print("НА КАКИЕ МЕТРИКИ СМОТРЕТЬ В ПЕРВУЮ ОЧЕРЕДЬ")
print("""
1. Главная метрика: RECALL (полнота)
   - Пропущенный отказ = авария, ложное срабатывание = лишняя проверка
   - Нам важно не пропустить отказ, лучше сделать ложную тревогу на работающем оборудовании.
   - Таким образом, важна высокая полнота

2. Вспомогательные метрики:
   - F1-score: баланс между полнотой и точностью
   - PR-AUC: объективно оценивает качество при дисбалансе классов

3. ROC-AUC вторична: может быть высокой даже при плохом recall
""")

print('')
print('XGBoost лучше справился с задачей, возьмем эту модель, чтобы предсказать alert-ы при пороге вероятности 0.05 на validation-части')

results = pd.DataFrame({
    'sample_id': range(len(y_test)),
    'actual': y_test.values,
    'probability': xgb_proba,
    'alert': xgb_proba >= 0.05
})
print('sample id - порядковый номер объекта в тестовой выборке.')
print('Таблица sample id - actual - probability - alert для XGBoost, порог тревоги 0.05:')
print(results.head(20))
print('')
print(f'Recall при пороге вероятности 0.05: {recall_score(y_test, (xgb_proba >= 0.05).astype(int))}')