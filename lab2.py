import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 1. Завантаження даних

try:
    df = pd.read_csv("students.csv", sep=';')
except:
    df = pd.read_csv("students.csv")

print("Перші 5 рядків:")
print(df.head())

# 2. Видаляємо текст

if "name" in df.columns:
    df = df.drop(columns=["name"])

# 3. Створюємо класи (ЦІЛЬ)


df["passed"] = df["exam_score"].apply(lambda x: 1 if x >= 70 else 0)

X = df[["age", "hours_studied", "attendance"]]
y = df["passed"]

print("\nРозподіл класів:")
print(y.value_counts())

# 5. Видаляємо NaN (ОБОВ'ЯЗКОВО)

data = pd.concat([X, y], axis=1).dropna()

X = data[["age", "hours_studied", "attendance"]]
y = data["passed"]

# 6. Train/Test

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Logistic Regression

model_lr = LogisticRegression(max_iter=200)
model_lr.fit(X_train, y_train)

y_pred_lr = model_lr.predict(X_test)

print("\n=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))
print("Classification Report:")
print(classification_report(y_test, y_pred_lr))

# 8. KNN

model_knn = KNeighborsClassifier(n_neighbors=3)
model_knn.fit(X_train, y_train)

y_pred_knn = model_knn.predict(X_test)

print("\n=== KNN ===")
print("Accuracy:", accuracy_score(y_test, y_pred_knn))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_knn))
print("Classification Report:")
print(classification_report(y_test, y_pred_knn))

# 9. Порівняння

acc_lr = accuracy_score(y_test, y_pred_lr)
acc_knn = accuracy_score(y_test, y_pred_knn)

print("\n=== ПОРІВНЯННЯ ===")
print("Logistic Regression:", acc_lr)
print("KNN:", acc_knn)

if acc_lr > acc_knn:
    print("Краща модель: Logistic Regression")
else:
    print("Краща модель: KNN")