import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report

# -------------------------------
# 1. CARGA DE DATOS
# -------------------------------
df = pd.read_csv("datos_clientes.csv")

# -------------------------------
# 2. ANALISIS EXPLORATORIO (EDA)
# -------------------------------
print("Primeros registros:")
print(df.head())

print("\nInformación del dataset:")
print(df.info())

print("\nEstadísticas descriptivas:")
print(df.describe())

# Distribución de la variable objetivo
df['comprara_producto'].value_counts().plot(kind='bar')
plt.title("Distribución de la variable objetivo")
plt.xlabel("Comprará producto")
plt.ylabel("Cantidad")
plt.show()

# -------------------------------
# 3. DEFINICION DE VARIABLES
# -------------------------------
X = df[['edad', 'ingresos', 'compras_recientes']]
y = df['comprara_producto']

# -------------------------------
# 4. DIVISION DE DATOS
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# ------------------------------
# 5. ENTRENAMIENTO DEL MODELO
# -------------------------------
modelo = DecisionTreeClassifier(
    criterion='gini',
    max_depth=3,
    random_state=42
)

modelo.fit(X_train, y_train)

# -------------------------------
# 6. PREDICCIONES
# -------------------------------
y_pred = modelo.predict(X_test)

# -------------------------------
# 7. EVALUACION DEL MODELO
# -------------------------------
matriz_confusion = confusion_matrix(y_test, y_pred)
print("\nMatriz de Confusión:")
print(matriz_confusion)

print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred))