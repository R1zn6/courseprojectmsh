# Класифікатор кредитного ризику: SMOTE проти базової моделі

Курсова робота з дисципліни «Методи та системи штучного інтелекту».

## Структура папки

```
credit_risk_smote_project/
├── README.md
├── requirements.txt              версії бібліотек
├── data/
│   ├── credit_default.csv        UCI Default of Credit Card Clients (30 000 рядків)
│   └── bankruptcy.csv            UCI Taiwanese Bankruptcy Prediction (6 819 рядків)
├── src/
│   └── credit_risk_smote.py      увесь експеримент (точка входу)
├── notebooks/
│   └── course_work.ipynb         ноутбук: запуск, таблиці, графіки, висновки
└── results/
    ├── credit/                   таблиці (csv), графіки (png), summary.json, run.log
    └── bankruptcy/
```

## Як запустити

Встановити залежності:

```
pip install -r requirements.txt
```

**Варіант 1: ноутбук (рекомендовано).** Відкрити `notebooks/course_work.ipynb` у Jupyter або Google Colab і виконати всі комірки (Run all). У Colab спочатку завантажити всю папку проєкту й змонтувати її. Повний запуск займає близько 10–15 хвилин.
Щоб лише переглянути збережені результати без перерахунку, поставити `RUN_EXPERIMENT = False` у другій комірці.

**Варіант 2: скрипт.**

```
python src/credit_risk_smote.py --dataset credit     --data data/credit_default.csv --out results/credit
python src/credit_risk_smote.py --dataset bankruptcy --data data/bankruptcy.csv     --out results/bankruptcy
```

Прапорець `--no-imbalance` пропускає додатковий експеримент із різним рівнем дисбалансу (швидший запуск).

## Протокол порівняння

- Базова лінія: логістична регресія без балансування класів (зафіксована до експерименту).
- Стратифіковане розбиття 80/20, `random_state = 42`.
- SMOTE (SMOTENC для даних із категоріальними ознаками) застосовується лише до навчальної частини, усередині `imblearn.Pipeline`, тому витоку даних немає.
- Моделі: логістична регресія та Random Forest у трьох варіантах: baseline, SMOTE, `class_weight='balanced'`.
- Метрики: Recall, Precision, F1, ROC-AUC, PR-AUC, Accuracy; поріг 0,5 та поріг, підібраний на train.
- Парний bootstrap (1000 повторів) для 95% інтервалів різниці.
- Додатковий експеримент: штучне зменшення частки позитивного класу в train.
- Критерій успіху (до експерименту): для LR baseline → LR + SMOTE Recall зростає щонайменше на 0,05, а PR-AUC падає не більше ніж на 0,02.

## Джерела даних

- Yeh I-C., Lien C-H. The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 2009. UCI Machine Learning Repository.
- Liang D., Lu C.-C., Tsai C.-F., Shih G.-A. Financial ratios and corporate governance indicators in bankruptcy prediction. European Journal of Operational Research, 2016. UCI Machine Learning Repository.

Ліцензії та точні бібліографічні описи перевірте на сторінках датасетів UCI перед оформленням списку джерел за ДСТУ 8302:2015.
