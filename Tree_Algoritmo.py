import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. CARGA DE DATOS
ruta_script = os.path.dirname(os.path.abspath(__file__))
data_file = os.path.join(ruta_script, "Encuesta_Limpia_Fin_de_Curso.xlsx")
data = pd.read_excel(data_file)

# 2. DEFINICIÓN DE VARIABLES

# 2. VARIABLES (USAMOS LA CATEGÓRICA ORIGINAL)
y = data['Target_Constancia_Para_Concluir'] # Sin transformación binaria
variables_x = [
    'X_Satisfaccion_Necesidades_Formacion',
    'X_Mejora_Desarrollo_Profesional',
    'X_Habilidades_Previas_TIC_Estudio',
    'X_Competencias_Uso_Plataforma',
    'X_Adquisicion_Conocimientos_Basicos',
    'X_Experiencia_Practica_Energia'
]
X = data[variables_x]

# 3. DIVISIÓN DEL DATASET
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. ENTRENAMIENTO DEL MODELO
# Limitamos la profundidad a 3 para cumplir con una visualización clara
arbol = DecisionTreeClassifier(max_depth=3, random_state=42)
arbol.fit(X_train, y_train)

# 5. EVALUACIÓN Y REPORTE
preds = arbol.predict(X_test)
print(f"Precisión del Árbol de Decisión: {accuracy_score(y_test, preds):.4f}")
print("\nReporte detallado:")
print(classification_report(y_test, preds))

# 7. LAS 5 PREDICCIONES Y SU GRÁFICA
casos_estudiantes = [
    [4, 4, 4, 4, 4, 4],  # Excelente
    [1, 1, 1, 1, 1, 1],  # Riesgo
    [4, 4, 1, 1, 2, 2],  # Motivado sin TIC
    [3, 3, 3, 3, 3, 3],  # Promedio
    [2, 3, 1, 2, 2, 2]   # Desinteresado
]
nombres_perfiles = ["Excelente", "En Riesgo", "Motivado sin TIC", "Promedio", "Desinteresado"]
resultados_predichos = []

print("\n--- RESULTADOS DE LAS 5 PREDICCIONES ---")
for i, datos in enumerate(casos_estudiantes):
    pred = arbol.predict([datos])[0]
    resultados_predichos.append(pred)
    print(f"Caso {i+1} ({nombres_perfiles[i]}): Nivel de Éxito {pred}")

plt.figure(figsize=(10, 6))
colores = sns.color_palette("viridis", len(nombres_perfiles))
sns.barplot(x=nombres_perfiles, y=resultados_predichos, palette=colores)
plt.axhline(y=3, color='red', linestyle='--', label='Umbral de Éxito (3)')
plt.title('Niveles de Éxito Predichos por el Árbol para los 5 Perfiles')
plt.ylabel('Nivel de Constancia (1-4)')
plt.ylim(0, 4.5)
plt.legend()
plt.savefig(os.path.join(ruta_script, "Grafica_Predicciones_Arbol.png"))
plt.show()
# 5. EVALUACIÓN Y MATRIZ DE CONFUSIÓN
preds = arbol.predict(X_test)
acc_arbol = accuracy_score(y_test, preds)

print(f"Precisión del Árbol de Decisión: {acc_arbol:.4f}")

# Gráfica 1: Matriz de Confusión
plt.figure(figsize=(7, 5))
sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt='d', cmap='Greens',
            xticklabels=['No Éxito (Pred)', 'Éxito (Pred)'],
            yticklabels=['No Éxito (Real)', 'Éxito (Real)'])
plt.title(f'Matriz de Confusión - Árbol de Decisión')
plt.savefig(os.path.join(ruta_script, "Matriz_Confusion_Arbol.png"))
plt.show()


