"""
===============================================================================
                            UNIVERSIDAD DE GUADALAJARA
===============================================================================
Actividad 4: Regresion lineal multiple
Implementación usando Scikit-Learn
Ingeniería en Computación
Aprendizaje Máquina
Sección D02
Profesora: María Fernanda López Aramburo

INTEGRANTES DEL EQUIPO:
- Barragán Gradilla Alvaro               Código: 223991535
- Nancy Margarita Hernández Valderrábano Código: 220932465  
- León Knight Daniel                     Código: 223992825

Fecha: Lunes 25 de agosto de 2025
===============================================================================
"""

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import random
# Gráfico 3D para regresión multiple
from mpl_toolkits.mplot3d import Axes3D



print("=== Regresion Lineal Multiple ===")
# Datos para regresion multiple

# Variable independiente 1: Horas de Estudio
horasEstudio = np.array([5, 20, 5, 15, 10, 8, 12, 18, 6, 14, 9, 16, 7, 11, 13, 4, 17, 19, 3, 10, 6, 14, 8, 12, 15, 7, 9, 11, 13, 16])
# Variable independiente 2: Tareas Realizadas  
tareasRealizadas = np.array([8, 2, 9, 11, 10, 7, 10, 3, 8, 12, 9, 5, 6, 11, 8, 10, 4, 1, 12, 7, 9, 6, 8, 10, 5, 11, 7, 9, 12, 4])
# Variable dependiente: Calificacion Real
calificacionReal = np.array([10, 30, 20, 25, 15, 18, 22, 28, 12, 24, 17, 26, 14, 23, 21, 8, 27, 32, 6, 19, 13, 25, 16, 20, 29, 15, 18, 12, 24, 31])
# Combinar las variables independientes en una matriz 
# np.column_stack(arrays): Combina arrays como columnas en una matriz 2D
matrizX = np.column_stack((horasEstudio, tareasRealizadas))
vectorY = calificacionReal



# Crear y entrenar el modelo
modeloRegresion = LinearRegression()
# fit(X, y): Entrena el modelo con datos X (caracteristicas) y y (objetivo)
modeloRegresion.fit(matrizX, vectorY)



# Dividir datos en entrenamiento y prueba (80/20)
# train_test_split(X, y, test_size, random_state): Divide datos en entrenamiento/prueba
# X: matriz de caracteristicas, y: vector objetivo, test_size: porcentaje para prueba, random_state: semilla aleatoria
xTrain, xTest, yTrain, yTest = train_test_split(matrizX, vectorY, test_size=0.2, random_state=42)

# Hacer predicciones
# predict(X): Predice valores usando el modelo entrenado con datos X
prediccionesModelo = modeloRegresion.predict(xTest)

# Generar predicciones para TODOS los datos originales
# predict(X): Predice valores para toda la matriz de datos
prediccionesCompletas = modeloRegresion.predict(matrizX)

print(f"\n=== PARAMETROS DEL MODELO ===")
print(f"Theta 0 (Intercepto): {modeloRegresion.intercept_:.4f}")
print(f"Theta 1 (Peso 'Estudio'): {modeloRegresion.coef_[0]:.4f}")
print(f"Theta 2 (Peso 'Tareas'): {modeloRegresion.coef_[1]:.4f}")
print(f"Ecuacion: y = {modeloRegresion.coef_[0]:.4f}x1 + {modeloRegresion.coef_[1]:.4f}x2 + {modeloRegresion.intercept_:.4f}")


# pd.DataFrame(diccionario): Crea tabla de datos a partir de diccionario con todos los 30 registros
dataFrameCompleto = pd.DataFrame({
    'horasEstudio': horasEstudio,
    'tareasRealizadas': tareasRealizadas, 
    'calificacionReal': calificacionReal,
    'calificacionPredicha': prediccionesCompletas.round(2),
    # abs(valor): Calcula diferencia absoluta (error) entre real y predicha
    'diferencia_error': abs(calificacionReal - prediccionesCompletas).round(2)
})

# sort_values(columna): Ordena DataFrame por columna especificada
dataFrameCompleto = dataFrameCompleto.sort_values('horasEstudio').reset_index(drop=True)
print(dataFrameCompleto)

print(f"\n=== ESTADISTICAS DEL DATAFRAME ===")
print(f"Total de registros: {len(dataFrameCompleto)}")
print(f"Error promedio: {dataFrameCompleto['diferencia_error'].mean():.2f}")
print(f"Error maximo: {dataFrameCompleto['diferencia_error'].max():.2f}")
print(f"Error minimo: {dataFrameCompleto['diferencia_error'].min():.2f}")
print(f"Desviacion estandar del error: {dataFrameCompleto['diferencia_error'].std():.2f}")

# Calcular metricas de errores
# mean_squared_error(y_true, y_pred): Calcula error cuadratico medio entre valores reales y predichos
errorCuadraticoMedio = mean_squared_error(yTest, prediccionesModelo)
# np.sqrt(valor): Calcula raiz cuadrada del valor
raizErrorCuadraticoMedio = np.sqrt(errorCuadraticoMedio)
# r2_score(y_true, y_pred): Calcula coeficiente de determinacion R² (0 a 1, donde 1 es perfecto)
coeficienteDeterminacion = r2_score(yTest, prediccionesModelo)

print(f"\nResultados:")

print(f"MSE: {errorCuadraticoMedio:.2f}")
print(f"MSE Raiz: {raizErrorCuadraticoMedio:.2f}")
print(f"R2: {coeficienteDeterminacion:.4f}")

# plt.figure(figsize): Crea figura con tamaño especifico (ancho, alto) en pulgadas
figuraGraficos = plt.figure(figsize=(18, 5))

# Grafico 1: Datos de entrenamiento y prueba
# add_subplot(posicion, projection): Agrega subgrafico en posicion especifica con proyeccion 3D
ejeGrafico1 = figuraGraficos.add_subplot(131, projection='3d')
# scatter(x, y, z, color, label, alpha): Crea grafico de puntos 3D
# x,y,z: coordenadas, color: color puntos, label: etiqueta leyenda, alpha: transparencia (0-1)
ejeGrafico1.scatter(xTrain[:, 0], xTrain[:, 1], yTrain, color='blue', label='Entrenamiento', alpha=0.7)
ejeGrafico1.scatter(xTest[:, 0], xTest[:, 1], yTest, color='red', label='Prueba', alpha=0.7)
ejeGrafico1.set_xlabel('Horas de Estudio')
ejeGrafico1.set_ylabel('Tareas Realizadas')
ejeGrafico1.set_zlabel('Calificacion')

ejeGrafico1.set_title('Datos de Entrenamiento y Prueba')
# legend(): Muestra leyenda con las etiquetas definidas en label
ejeGrafico1.legend()

# Grafico 2: Con predicciones
ejeGrafico2 = figuraGraficos.add_subplot(132, projection='3d')
ejeGrafico2.scatter(xTest[:, 0], xTest[:, 1], yTest, color='red', label='Real', alpha=0.7)
ejeGrafico2.scatter(xTest[:, 0], xTest[:, 1], prediccionesModelo, color='green', label='Prediccion', alpha=0.7)
ejeGrafico2.set_xlabel('Horas de Estudio')
ejeGrafico2.set_ylabel('Tareas Realizadas')
ejeGrafico2.set_zlabel('Calificacion')
ejeGrafico2.set_title('Real vs Prediccion')
ejeGrafico2.legend()

# Grafico 3: Plano 3D de regresion (superficie del modelo)
ejeGrafico3 = figuraGraficos.add_subplot(133, projection='3d')

# Crear una malla de puntos para el plano
# np.linspace(inicio, fin, num_puntos): Crea array con valores equidistantes entre inicio y fin
horasMalla = np.linspace(horasEstudio.min(), horasEstudio.max(), 20)
tareasMalla = np.linspace(tareasRealizadas.min(), tareasRealizadas.max(), 20)
# np.meshgrid(x, y): Crea rejilla 2D combinando arrays x e y para formar coordenadas
rejillaHoras, rejillaTareas = np.meshgrid(horasMalla, tareasMalla)

# Calcular las predicciones para cada punto de la malla
# ravel(): Aplana array multidimensional a 1D
mallaPuntos = np.column_stack((rejillaHoras.ravel(), rejillaTareas.ravel()))
# reshape(forma): Cambia forma del array manteniendo los datos
calificacionesMalla = modeloRegresion.predict(mallaPuntos).reshape(rejillaHoras.shape)

# Dibujar la superficie del plano de regresion
# plot_surface(X, Y, Z, alpha, cmap, edgecolor): Crea superficie 3D
# X,Y,Z: coordenadas superficie, alpha: transparencia, cmap: mapa colores, edgecolor: color bordes
superficieModelo = ejeGrafico3.plot_surface(rejillaHoras, rejillaTareas, calificacionesMalla, 
                             alpha=0.6, cmap='viridis', edgecolor='black')
# Superponer los datos reales
# s: tamaño puntos
ejeGrafico3.scatter(matrizX[:, 0], matrizX[:, 1], vectorY, color='red', s=50, alpha=0.8, label='Datos Reales')
ejeGrafico3.set_xlabel('Horas de Estudio')
ejeGrafico3.set_ylabel('Tareas Realizadas')
ejeGrafico3.set_zlabel('Calificacion')
ejeGrafico3.set_title('Plano de Regresion 3D')
ejeGrafico3.legend()

# tight_layout(): Ajusta automaticamente espaciado entre subgraficos
plt.tight_layout()
# show(): Muestra la figura en pantalla
plt.show()




