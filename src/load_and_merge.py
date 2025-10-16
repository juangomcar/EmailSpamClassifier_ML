import pandas as pd
import os

# Rutas de los archivos
data_dir = "data/raw"
processed_dir = "data/processed"

# Crear directorio processed si no existe
os.makedirs(processed_dir, exist_ok=True)

# Función para cargar CSV con manejo de codificación
def load_csv_with_encoding(filepath):
    """Intenta cargar un CSV con diferentes codificaciones"""
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252', 'utf-16']
    
    for encoding in encodings:
        try:
            return pd.read_csv(filepath, encoding=encoding)
        except (UnicodeDecodeError, Exception):
            continue
    
    raise ValueError(f"No se pudo cargar {filepath} con ninguna codificación")

# Cargar todos los datasets
print("Cargando datasets...")
email_classification = load_csv_with_encoding(f"{data_dir}/email_classification_dataset.csv")
mail_data = load_csv_with_encoding(f"{data_dir}/mail_data.csv")
spam_csv = load_csv_with_encoding(f"{data_dir}/spam.csv")
spam_ham_spanish_test = load_csv_with_encoding(f"{data_dir}/spam_ham_spanish_test.csv")
spam_ham_spanish_train = load_csv_with_encoding(f"{data_dir}/spam_ham_spanish_train.csv")

print("Datasets cargados:")
print(f"  - email_classification: {len(email_classification)} registros")
print(f"  - mail_data: {len(mail_data)} registros")
print(f"  - spam.csv: {len(spam_csv)} registros")
print(f"  - spam_ham_spanish_test: {len(spam_ham_spanish_test)} registros")
print(f"  - spam_ham_spanish_train: {len(spam_ham_spanish_train)} registros")

# Estandarizar cada dataset
print("\nEstandarizando datasets:")

# 1. email_classification: mantener TODOS sin eliminar duplicados
print("  email_classification: (MANTENER TODOS - no eliminar duplicados internos)")
df1 = pd.DataFrame({
    'message': email_classification['email'],
    'label': email_classification['label'],
    'source': 'email_classification'
})
print(f" {len(df1)} registros")

# 2. mail_data
print("  mail_data:")
df2 = pd.DataFrame({
    'message': mail_data['Message'],
    'label': mail_data['Category'],
    'source': 'mail_data'
})
df2 = df2.drop_duplicates(subset=['message', 'label'], keep='first')
print(f" {len(df2)} registros (después de deduplicar internamente)")

# 3. spam.csv
print("  spam.csv:")
df3 = pd.DataFrame({
    'message': spam_csv['v2'],
    'label': spam_csv['v1'],
    'source': 'spam.csv'
})
df3 = df3.drop_duplicates(subset=['message', 'label'], keep='first')
print(f"    {len(df3)} registros (después de deduplicar internamente)")

# 4. spam_ham_spanish_test
print("  spam_ham_spanish_test:")
df4 = pd.DataFrame({
    'message': spam_ham_spanish_test['mensaje'],
    'label': spam_ham_spanish_test['tipo'],
    'source': 'spam_ham_spanish_test'
})
df4 = df4.drop_duplicates(subset=['message', 'label'], keep='first')
print(f"    {len(df4)} registros (después de deduplicar internamente)")

# 5. spam_ham_spanish_train
print("  spam_ham_spanish_train:")
df5 = pd.DataFrame({
    'message': spam_ham_spanish_train['mensaje'],
    'label': spam_ham_spanish_train[' tipo'],
    'source': 'spam_ham_spanish_train'
})
df5 = df5.drop_duplicates(subset=['message', 'label'], keep='first')
print(f"    {len(df5)} registros (después de deduplicar internamente)")

# Combinar: email_classification primero (todo), luego el resto sin duplicados de ec
print("\nCombinando datasets...")
combined = pd.concat([df1, df2, df3, df4, df5], ignore_index=True)
print(f"Dataset combinado (antes de limpieza): {len(combined)} registros")

# Limpieza básica: eliminar filas completamente vacías
combined = combined.dropna(subset=['message'])
print(f"Después de eliminar mensajes vacíos: {len(combined)} registros")

# Convertir a string y eliminar espacios en blanco excesivos
combined['message'] = combined['message'].astype(str).str.strip()
combined['label'] = combined['label'].astype(str).str.lower().str.strip()

# Eliminar duplicados SOLO entre los datasets que no son email_classification
# Es decir: mantener email_classification intacto, deduplicar el resto
print("\nDeduplicación inteligente:")
print("  - email_classification: MANTENER TODOS (sin deduplicar)")
print("  - Otros datasets: eliminar duplicados entre sí")

ec_rows = combined[combined['source'] == 'email_classification'].copy()
other_rows = combined[combined['source'] != 'email_classification'].copy()

# Deduplicar otros datasets entre sí (pero no contra email_classification)
other_rows_dedup = other_rows.drop_duplicates(subset=['message', 'label'], keep='first')

# Combinar nuevamente
combined_cleaned = pd.concat([ec_rows, other_rows_dedup], ignore_index=True)

print(f"Después de deduplicación inteligente: {len(combined_cleaned)} registros")

# Mostrar distribución de etiquetas
print("\nDistribución de etiquetas:")
print(combined_cleaned['label'].value_counts())

print("\nRegistros por source:")
print(combined_cleaned['source'].value_counts())

# Guardar el archivo limpio (sin la columna source)
output_path = f"{processed_dir}/cleaned_combined_emails.csv"
combined_cleaned.drop('source', axis=1).to_csv(output_path, index=False, encoding='utf-8')
print(f"\nArchivo guardado en: {output_path}")
print(f"Total de registros guardados: {len(combined_cleaned)}")