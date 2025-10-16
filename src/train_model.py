# ENTRENAMIENTO Y COMPARACIÓN DE MODELOS

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support
)

# CONFIGURACIÓN

DATA_PATH = "data/processed/cleaned_combined_emails.csv"
MODEL_DIR = "models"
REPORT_DIR = "reports"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

print("="*85)
print("SISTEMA DE DETECCIÓN DE SPAM - ENTRENAMIENTO Y COMPARACIÓN DE MODELOS".center(85))
print("="*85)

# CARGA DE DATOS

df = pd.read_csv(DATA_PATH)
print(f"\nDataset cargado: {DATA_PATH}")
print(f"Total de registros: {len(df):,}")

label_counts = df['label'].value_counts()
print("\nDistribución de clases:")
for label, count in label_counts.items():
    print(f"  - {label:<6}: {count:>6} registros ({(count/len(df))*100:.2f}%)")

# PREPROCESAMIENTO

X = df["message"].astype(str)
y = df["label"].map(lambda x: 1 if "spam" in x.lower() else 0)

# 25% de test y 75% de train
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Vectorizador TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True,
    max_features=5000,
    ngram_range=(1, 2)
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# COMPARACIÓN ENTRE MODELOS

print("\nEntrenando y comparando modelos...\n")

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=2000, n_jobs=-1),
    "Linear SVM": CalibratedClassifierCV(LinearSVC(), cv=5), 
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
}

results = []
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')

    results.append({
        "Modelo": name,
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })
    print(f"{name:20} → Accuracy: {acc:.4f} | F1: {f1:.4f}")

results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False)
print("\nRESULTADOS COMPARATIVOS")
print(results_df.to_string(index=False))

# VISUALIZACIÓN DE COMPARACIÓN

plt.figure(figsize=(8,5))
sns.barplot(data=results_df, x="Modelo", y="F1-Score", palette="viridis")
plt.title("Comparación de Modelos (F1-Score)", fontsize=13, pad=10)
plt.ylabel("F1-Score")
plt.ylim(0.85, 1.0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/model_comparison.png", dpi=300)
plt.show()

# SELECCIÓN DEL MEJOR MODELO

best_model_name = results_df.iloc[0]["Modelo"]
best_model = models[best_model_name]
print(f"\nMejor modelo seleccionado: {best_model_name.upper()}")

# Reentrenar con todos los datos
best_model.fit(vectorizer.transform(X), y)

# Guardar modelo y vectorizador
joblib.dump(best_model, f"{MODEL_DIR}/best_model.pkl")
joblib.dump(vectorizer, f"{MODEL_DIR}/tfidf_vectorizer.pkl")
print(f"Guardado en: {MODEL_DIR}/best_model.pkl")

# EVALUACIÓN DETALLADA DEL MEJOR MODELO

y_pred_best = best_model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred_best)
cm = confusion_matrix(y_test, y_pred_best)
report = classification_report(y_test, y_pred_best, output_dict=True)

print("\nEVALUACIÓN DETALLADA DEL MEJOR MODELO")
print("-"*85)
print(f" Modelo evaluado: {best_model_name}")
print(f" Precisión global: {acc*100:.2f}%")
print("-"*85)
print(classification_report(y_test, y_pred_best, target_names=["Ham (legit)", "Spam"]))
print("-"*85)

# VISUALIZACIONES

# Matriz de confusión
plt.figure(figsize=(6, 5))
sns.set(font_scale=1.1)
sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", cbar=False,
            xticklabels=["Pred: Ham", "Pred: Spam"],
            yticklabels=["Real: Ham", "Real: Spam"],
            linewidths=1, linecolor='white')
plt.title(f"Matriz de Confusión - Mejor Modelo: {best_model_name}", pad=15, fontsize=13)
plt.xlabel("Predicción del modelo")
plt.ylabel("Etiqueta real")
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/confusion_matrix_best.png", dpi=300)
plt.show()

# Métricas por clase
metrics_df = pd.DataFrame(report).transpose()[["precision", "recall", "f1-score"]].iloc[:2]
metrics_df.index = ["Ham", "Spam"]

metrics_df.plot(kind="bar", figsize=(6,4),
                color=["#1E90FF", "#32CD32", "#FFA500"], edgecolor="black")
plt.title(f"Rendimiento del Mejor Modelo ({best_model_name})", fontsize=13, pad=10)
plt.ylabel("Puntuación (0–1)")
plt.ylim(0.85, 1.0)
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.legend(loc="upper left", frameon=True, title="Métrica")
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/metrics_per_class_best.png", dpi=300)
plt.show()
