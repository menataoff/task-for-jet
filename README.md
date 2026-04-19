# ML / прогнозирование отказа оборудования

Задача решена, все пояснения, выводы выводятся при запуске ml_solution.py

Версия Python: 3.12

Датасет: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
## Структура проекта
project/  
├── README.md  
├── ai4i2020.csv  
├── ml_solution.py  
└── requirements.txt   

## Запуск

```bash
pip install -r requirements.txt
python ml_solution.py
```
или для Linux
```bash
pip3 install -r requirements.txt
python3 ml_solution.py
```
## Результат
Скрипт выводит:

- информацию о датасете (размер, типы, пропуски, дисбаланс классов)

- предобработку 

- метрики двух моделей: XGBoost и Random Forest

- сравнение моделей, обоснование выбора метрики Recall

- таблицу sample_id | actual | probability | alert для XGBoost (alert = True при вероятности ≥ 0.05)

## Вывод
Лучшая модель — XGBoost.  
Recall при пороге 0.05: 0.87.