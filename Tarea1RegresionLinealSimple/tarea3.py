"""
===============================================================================
                            UNIVERSIDAD DE GUADALAJARA
===============================================================================
Actividad 3: Regresión lineal simple
Implementación usando Scikit-Learn
Ingeniería en Computación
Aprendizaje Máquina
Sección D02
Profesora: María Fernanda López Aramburo

INTEGRANTES DEL EQUIPO:
- Barragán Gradilla Alvaro               Código: 223991535
- Nancy Margarita Hernández Valderrábano Código: 220932465  
- León Knight Daniel                     Código: 223992825

Fecha: Domingo 24 de agosto de 2025
===============================================================================
"""

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import random



print("=== Regresión Lineal Simple ===")

# Datos de ejemplo: años de experiencia vs salario
experiencia = np.array([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])
salario = np.array([12,14,17,19,22,25,27,30,32,35,42,44,46,48,51,55])

# convertir a 2D para sklearn
X = experiencia.reshape(-1, 1)
y = salario

#Mostar datos
print(f"Datos cargados: {len(X)} puntos")
print(f"Experiencia: {experiencia.min()} a {experiencia.max()} años")
print(f"Salario: {salario.min()} a {salario.max()} mil MXN")

# Crear y entrenar el modelo
modelo = LinearRegression()
modelo.fit(X, y)

print(f"\nModelo entrenado:")
print(f"Pendiente: {modelo.coef_[0]:.2f}")
print(f"Interseccion: {modelo.intercept_:.2f}")
print(f"Ecuacion: y = {modelo.coef_[0]:.2f}x + {modelo.intercept_:.2f}")

# Dividir datos en entrenamiento y prueba (80/20)

#nRand = random.randint(0, 4294967295)  # Generar número aleatorio entre 0 y 2949

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Hacer predicciones
predicciones = modelo.predict(X_test)

# Calcular metricas de errores
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\nResultados:")
print(f"MSE: {mse:.2f}")
print(f"R²: {r2:.4f}")

plt.scatter(X_train, y_train, color='blue', label='Entrenamiento', alpha=0.7)
plt.scatter(X_test, y_test, color='red', label='Prueba', alpha=0.7)
plt.xlabel('Años de Experiencia')
plt.ylabel('Salario (miles MXN)')
plt.title('Datos sin Predicción')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Crear gráfico
plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, color='blue', label='Entrenamiento', alpha=0.7)
plt.scatter(X_test, y_test, color='red', label='Prueba', alpha=0.7)
plt.plot(X, modelo.predict(X), color='black', linewidth=2, label='Modelo')
plt.xlabel('Años de Experiencia')
plt.ylabel('Salario (miles MXN)')
plt.title('Regresión Lineal: Experiencia vs Salario')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Tabla de resultados
resultados = pd.DataFrame({
    #Una sola dimension de arreglo
    'Experiencia': X_test.flatten(),
    'Salario_Real': y_test,
    'Salario_Predicho': predicciones.round(1),
    'Error': abs(y_test - predicciones).round(1)
})

resultados = resultados.sort_values('Experiencia').reset_index(drop=True)
print("\nTabla de resultados:")
print(resultados)

print(f"\nResumen:")
print(f"- El modelo predice bastante bien (R² = {r2:.3f})")
print(f"- Error promedio: {resultados['Error'].mean():.1f} mil MXN")
print(f"- Por cada año de experiencia, el salario aumenta {modelo.coef_[0]:.1f} mil MXN")




