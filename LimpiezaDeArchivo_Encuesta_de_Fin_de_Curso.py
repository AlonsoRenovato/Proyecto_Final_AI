import pandas as pd
import os


# 1. CARGAMOS LOS DATOS.
ruta_script = os.path.dirname(os.path.abspath(__file__))
ruta_archivo = os.path.join(ruta_script, 'Encuesta_de_fin_del_curso.xlsx')

try:
    df = pd.read_excel(ruta_archivo)
    print(f"✅ Archivo cargado. Filas iniciales: {len(df)}")
except Exception as e:
    print(f"❌ Error: {e}")
    exit()


# 2. ELIMINAMOS LAS COLUMNAS BASURA. (Limpieza Horizontal)
df = df.dropna(axis=1, how='all')


# 3. REPARAMOS LOS MOJIBAKES (UTF-8 FIX)
def reparar_encoding(texto):
    if isinstance(texto, str):
        try:
            return texto.encode('latin-1').decode('utf-8').strip()
        except:
            return texto.strip()
    return texto

df.columns = [reparar_encoding(col) for col in df.columns]
columnas_texto = df.select_dtypes(include=['object']).columns
for col in columnas_texto:
    df[col] = df[col].apply(reparar_encoding)

print("✅ Texto reparado (UTF-8).")


# 4. RENOMBRAMOS INTELIGENTEMENTE LAS VARIABLES PREDICTORAS Y LA VARIABLE OBJETIVO.
# Mapeo de nombres basado en palabras clave (Corrección del Filtro 'Correo')
mapa_nombres = {
    # Variable Objetivo (y):
    'constancia':             'Target_Constancia_Para_Concluir',
    
    # Variables Predictoras (X):
    'satisfizo':              'X_Satisfaccion_Necesidades_Formacion',
    'desarrollo':             'X_Mejora_Desarrollo_Profesional',
    'negocio':                'X_Mejora_Oportunidades_Negocio',
    'relaciones':             'X_Relaciones_Profesionales_Afines',
    'académica':              'X_Mejora_Formacion_Academica',
    'habilidades':            'X_Habilidades_Previas_TIC_Estudio',
    'competencias digitales': 'X_Mejora_Competencias_Digitales',
    'plataforma':             'X_Competencias_Uso_Plataforma',
    'información':            'X_Competencias_Buscar_Informacion',
    'redes sociales':         'X_Uso_Redes_Fines_Academicos',
    'conocimientos':          'X_Adquisicion_Conocimientos_Basicos',
    'experiencia práctica':   'X_Experiencia_Practica_Energia'
}

nuevos_nombres = {}
variables_modelo = []

for col in df.columns:
    col_lower = col.lower()
    
    # FILTRO CORREGIDO.
    # Solo saltamos si es explícitamente la columna de EMAIL o el NOMBRE del curso.
    # Ya no saltamos solo por contener la palabra "correo".
    if 'dirección de correo' in col_lower or col_lower == 'email_address':
        continue 
    if 'nombre del mooc' in col_lower:
        continue

    # Búsqueda de coincidencia.
    for key, new_name in mapa_nombres.items():
        if key in col_lower:
            nuevos_nombres[col] = new_name
            variables_modelo.append(new_name)
            break

df = df.rename(columns=nuevos_nombres)
print(f"✅ Variables identificadas y renombradas: {len(variables_modelo)}.")


# 5. CONVERSIÓN NUMÉRICA DE RESPUESTAS (Escala Likert).
escala_likert = {
    "Muy de acuerdo": 4,
    "De acuerdo": 3,
    "En desacuerdo": 2,
    "Muy en desacuerdo": 1
}

# Solo convertimos las columnas que son parte del modelo.
for col in variables_modelo:
    if col in df.columns:
        df[col] = df[col].map(escala_likert)

print("✅ Respuestas convertidas a números.")

# 6. FILTRO FINAL. (Limpieza Vertical Estricta)
# Elimina cualquier fila que tenga AL MENOS UN dato faltante (sea nombre, respuesta o lo que sea).
filas_antes = len(df)
df_final = df.dropna() 
filas_despues = len(df_final)

# 7. GUARDAR EL ARCHIVO LIMPIO.
ruta_guardado = os.path.join(ruta_script, 'Encuesta_Limpia_Fin_de_Curso.xlsx')
df_final.to_excel(ruta_guardado, index=False)

print(f"\n--- REPORTE FINAL ---")
print(f"Filas originales: {filas_antes}")
print(f"Filas finales:    {filas_despues}")
print(f"Variables Modelo: {len(variables_modelo)} (Deben ser 13)")
print(f"✅ Archivo final guardado en: {ruta_guardado}")