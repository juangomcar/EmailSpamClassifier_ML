import joblib
import os

# CONFIGURACIÓN
MODEL_PATH = "models/best_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

# CARGAR MODELO Y VECTORIZADOR

print("="*75)
print("PREDICCIÓN DE MENSAJES CON EL MODELO DE DETECCIÓN DE SPAM".center(75))
print("="*75)

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError(" No se encontraron los archivos del modelo entrenado. Ejecuta 'train_model.py' primero.")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
print("Modelo y vectorizador cargados correctamente.\n")

# FUNCIÓN DE PREDICCIÓN

def predict_message(message: str):
    """Recibe un texto y devuelve la predicción con porcentaje"""
    X_vec = vectorizer.transform([message])
    prediction = model.predict(X_vec)[0]
    proba = model.predict_proba(X_vec)[0]
    prob_spam = proba[1]
    prob_ham = proba[0]

    label = "SPAM" if prediction == 1 else "HAM"
    print(f"\nMensaje: {message}")
    print(f"Predicción: {label}")
    print(f"   Probabilidad SPAM: {prob_spam*100:.2f}% | HAM: {prob_ham*100:.2f}%")
    print("-"*75)

# LOOP INTERACTIVO

while True:
    msg = input("\nEscribe un mensaje para analizar (ENTER para salir):\n> ")
    if not msg.strip():
        break
    predict_message(msg)
