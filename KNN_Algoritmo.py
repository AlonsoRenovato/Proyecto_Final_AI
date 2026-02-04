import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. CARGA DE DATOS
ruta_script = os.path.dirname(os.path.abspath(__file__))
data_file = os.path.join(ruta_script, "Encuesta_Limpia_Fin_de_Curso.xlsx")
data = pd.read_excel(data_file)

print("Our Student Data: ")
print(data.head())
print(f"\nTotal Students: {len(data)}")

# 2. DEFINICIÓN DE VARIABLES (X e Y)
# Transformación binaria: Éxito (1) para valores >= 3, No éxito (0) para < 3
data['Y_Exito'] = data['Target_Constancia_Para_Concluir'].apply(lambda x: 1 if x >= 3 else 0)

variables_x = [
    'X_Satisfaccion_Necesidades_Formacion',
    'X_Mejora_Desarrollo_Profesional',
    'X_Habilidades_Previas_TIC_Estudio',
    'X_Competencias_Uso_Plataforma',
    'X_Adquisicion_Conocimientos_Basicos',
    'X_Experiencia_Practica_Energia'
]

X = data[variables_x]
y = data['Y_Exito']

# 3. DIVISIÓN DEL DATASET
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. ENTRENAMIENTO Y OPTIMIZACIÓN (Prueba de K: 3, 5, 7, 9)
ks = [3, 5, 7, 9]
mejor_acc = 0
mejor_k = 0
historial_acc = []

print("\n--- Evaluando el mejor valor de K ---")
for k in ks:
    modelo = KNeighborsClassifier(n_neighbors=k)
    modelo.fit(X_train, y_train)
    predicciones = modelo.predict(X_test)
    acc = accuracy_score(y_test, predicciones)
    historial_acc.append(acc)
    print(f"K={k} -> Precisión: {acc:.4f}")
    if acc > mejor_acc:
        mejor_acc = acc
        mejor_k = k

# Entrenamos el modelo final con el mejor K
knn_final = KNeighborsClassifier(n_neighbors=mejor_k)
knn_final.fit(X_train, y_train)


# ==========================================
# 5. GENERACIÓN DE LAS 5 PREDICCIONES (Rúbrica)
# ==========================================
# Definimos los 5 perfiles de estudiantes (Valores del 1 al 4)
casos_estudiantes = [
    [4, 4, 4, 4, 4, 4],  # 1. Estudiante Excelente (Todo 4)
    [1, 1, 1, 1, 1, 1],  # 2. Estudiante en Riesgo (Todo 1)
    [4, 4, 1, 1, 2, 2],  # 3. Motivado pero sin habilidades técnicas
    [3, 3, 3, 3, 3, 3],  # 4. Estudiante Promedio (Todo 3)
    [2, 3, 1, 2, 2, 2]   # 5. Estudiante Desinteresado
]

nombres_perfiles = [
    "Excelente (Perfil Ideal)", 
    "En Riesgo (Baja Satisfacción/TIC)", 
    "Motivado sin Habilidades TIC", 
    "Promedio (Aceptable)", 
    "Desinteresado / Dificultad Alta"
]

print("\n" + "="*40)
print("RESULTADOS DE LAS 5 PREDICCIONES LÓGICAS")
print("="*40)

for i, datos in enumerate(casos_estudiantes):
    prediccion = knn_final.predict([datos])
    resultado = "ÉXITO (Concluye)" if prediccion[0] == 1 else "NO ÉXITO (Deserta)"
    print(f"CASO {i+1}: {nombres_perfiles[i]}")
    print(f"   Variables X: {datos}")
    print(f"   Resultado del Modelo: {resultado}")
    print("-" * 40)

print(f"\nAnálisis finalizado con K={mejor_k} y Precisión del {mejor_acc:.2%}")

# GRÁFICA 1: OPTIMIZACIÓN DE K
plt.figure(figsize=(9, 5))
plt.plot(ks, historial_acc, marker='o', linestyle='--', color='teal', label='Precisión (Accuracy)')
plt.axvline(x=mejor_k, color='red', linestyle=':', label=f'Mejor K seleccionado ({mejor_k})')
plt.title('Optimización del Modelo KNN', fontsize=14)
plt.xlabel('Número de Vecinos (K)', fontsize=12)
plt.ylabel('Exactitud', fontsize=12)
plt.xticks(ks)
plt.legend(loc='lower right', shadow=True)
plt.grid(True, alpha=0.3)

output_path = os.path.expanduser("~\\Downloads\\Optimización_del_Modelo_KNN.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.show()

# GRÁFICA 2: MATRIZ DE CONFUSIÓN
y_pred = knn_final.predict(X_test)
plt.figure(figsize=(7, 5))
sns.heatmap(confusion_matrix(y_test, y_pred), 
            annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Éxito (Pred)', 'Éxito (Pred)'],
            yticklabels=['No Éxito (Real)', 'Éxito (Real)'])
plt.title(f'Matriz de Confusión Final (K={mejor_k})', fontsize=14)

output_path = os.path.expanduser("~\\Downloads\\Matriz_de_Confusión_KNN.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.show()

