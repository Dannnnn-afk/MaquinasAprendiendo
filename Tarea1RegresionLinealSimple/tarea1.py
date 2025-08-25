from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


print("=== Regresión Lineal Simple con Scikit-Learn ===")

# Variables
#Independiente (x)
x = np.array([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]) 
# Reshape for sklearn - IMPORTANT: assign the result back to x
x = x.reshape(-1, 1)
#Ejemplo de funcionamiento de reshape
# [[ 1]
#  [ 2]
#  [ 3]
#  [ 4]
#  [ 5]
#  [ 6]
#  [ 7]
#  [ 8]
#  [ 9]
#  [10]
#  [11]
#  [12]]
#Dependiente (y)
y = np.array([12,14,17,19,22,25,27,30,32,35,42,44,46,48,51,55])
n = len(x)
print(f"Datos cargados: {n} puntos")
print(f"Forma de X: {x.shape}")
print(f"Forma de y: {y.shape}")

#DImplementacion de linearModel
#class sklearn.linear_model.LinearRegression(*, fit_intercept=True, 
# copy_X=True, tol=1e-06, n_jobs=None, positive=False)[source]

# Implementar el modelo usando LinearRegression() de Scikit-learn.
# Llenar los datos en el modelo usando fit()
model = LinearRegression()
model.fit(x, y)
r2_full = model.score(x, y)  # R^2 en todos los datos
print(f"R² en datos completos: {r2_full:.4f}")
print(f"Coeficiente: {model.coef_[0]:.4f}")
print(f"Intercepto: {model.intercept_:.4f}")


# o Dividir el conjunto de datos en 80% entrenamiento y 20% prueba.
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# Returns
# splitting : list, length=2 * len(arrays)
# List containing train-test split of inputs.
#Comparar los resultados obtenidos manualmente con los del modelo
yPrediccion = model.predict(X_test)
# Calcular metricas de desempeño (MSE y R2)
mse = mean_squared_error(y_test, yPrediccion)
r2 = r2_score(y_test, yPrediccion)
print(f"MSE: {mse}, R2: {r2}")
#obtenido con Scikit-learn.
# Graficar los datos iniciales, diferenciando con colores los conjuntos de
# entrenamiento y prueba.
plt.scatter(X_train, y_train, color='black', label='Entrenamiento')
plt.scatter(X_test, y_test, color='blue', label='Prueba')
plt.plot(x, model.predict(x), color='red', label='Modelo Ajustado')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Regresión Lineal Simple con Scikit-Learn')
plt.legend()
plt.show()
# Al final mostrar en otro gráfico los datos junto con la recta ajustada del modelo.


# 4. Resultados en tabla y valores
# o Generar un DataFrame que contenga:

# ▪ Experiencia

# ▪ Salario real

# ▪ Salario predicho

# Mostrar el valor final de la pendiente y la intersección obtenidas por el
# modelo.


# Al final mostrar en otro gráfico los datos junto con la recta ajustada del
# modelo.


#resultado en tabla y valores


tabla = pd.DataFrame({
    "Experiencia": X_test.flatten(),
    "Salario real (mil MXN)": y_test.flatten(),
    "Salario predicho (mil MXN)": yPrediccion.flatten()
})
tabla.sort_values(by="Experiencia", inplace=True)
print("\nTabla de resultados:")
print(tabla)

# tabla = pd.DataFrame({
#     "Experiencia": X_test.flatten(),
#     "Salario real (mil MXN)": y_test.flatten(),
#     "Salario predicho (mil MXN)": y_pred.flatten()
# })
# print("\nTabla de resultados:")
# print(tabla)


