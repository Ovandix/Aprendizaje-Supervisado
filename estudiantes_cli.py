import json
import os
from typing import List, Dict, Any

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

DATA_PATH = "dataset_estudiantes.json"

SEMILLA = [
    {"horas_estudio": 2, "horas_juego": 20, "asistencia_pct": 55, "aprueba": 0},
    {"horas_estudio": 4, "horas_juego": 15, "asistencia_pct": 60, "aprueba": 0},
    {"horas_estudio": 6, "horas_juego": 10, "asistencia_pct": 65, "aprueba": 0},
    {"horas_estudio": 7, "horas_juego": 8, "asistencia_pct": 70, "aprueba": 0},
    {"horas_estudio": 8, "horas_juego": 6, "asistencia_pct": 72, "aprueba": 1},
    {"horas_estudio": 10, "horas_juego": 5, "asistencia_pct": 80, "aprueba": 1},
    {"horas_estudio": 11, "horas_juego": 4, "asistencia_pct": 85, "aprueba": 1},
    {"horas_estudio": 12, "horas_juego": 3, "asistencia_pct": 88, "aprueba": 1},
    {"horas_estudio": 13, "horas_juego": 2, "asistencia_pct": 90, "aprueba": 1},
    {"horas_estudio": 5, "horas_juego": 18, "asistencia_pct": 58, "aprueba": 0},
    {"horas_estudio": 9, "horas_juego": 7, "asistencia_pct": 75, "aprueba": 1},
    {"horas_estudio": 3, "horas_juego": 22, "asistencia_pct": 50, "aprueba": 0},
]

def cargar_o_crear_dataset(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(SEMILLA, f, indent=4, ensure_ascii=False)
        print(f"✅ Dataset creado: {path}")
        return SEMILLA.copy()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"📂 Dataset cargado: {path} (registros: {len(data)})")
    return data

def guardar_dataset(path: str, data: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    print(f"💾 Cambios guardados en {path} (total: {len(data)} registros)")

def entrenar_modelo(df: pd.DataFrame) -> Pipeline:
    X = df[["horas_estudio", "horas_juego", "asistencia_pct"]]
    y = df["aprueba"]
    # división simple para validar rápidamente (no imprescindible para predecir)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="liblinear", random_state=42))
    ])
    pipe.fit(X_train, y_train)
    acc = pipe.score(X_test, y_test)
    print(f"📊 Accuracy (validación rápida): {acc:.2f}")
    return pipe

def pedir_float(msj: str, minimo: float = None, maximo: float = None) -> float:
    while True:
        try:
            val = float(input(msj).strip().replace(",", "."))
            if minimo is not None and val < minimo:
                print(f"Debe ser ≥ {minimo}")
                continue
            if maximo is not None and val > maximo:
                print(f"Debe ser ≤ {maximo}")
                continue
            return val
        except ValueError:
            print("Ingresa un número válido, por favor.")

def pedir_int_01(msj: str) -> int:
    while True:
        val = input(msj).strip()
        if val in ("0", "1"):
            return int(val)
        print("Ingresa 0 o 1.")

def ver_todos_los_datos(data: List[Dict[str, Any]]) -> None:
    if not data:
        print("No hay registros.")
        return
    df = pd.DataFrame(data)
    print("\n=== TODOS LOS DATOS ===")
    print(df.to_string(index=False))

def agregar_y_predecir(modelo: Pipeline, data: List[Dict[str, Any]], guardar: bool) -> List[Dict[str, Any]]:
    print("\n>>> Nuevo ejemplo")
    he = pedir_float("Horas de estudio por semana: ", minimo=0)
    hj = pedir_float("Horas de juego por semana: ", minimo=0)
    ap = pedir_float("Asistencia (% 0-100): ", minimo=0, maximo=100)

    Xn = pd.DataFrame([[he, hj, ap]],
                      columns=["horas_estudio", "horas_juego", "asistencia_pct"])
    pred = int(modelo.predict(Xn)[0])
    prob = float(modelo.predict_proba(Xn)[0][1])

    texto = "APRUEBA" if pred == 1 else "NO APRUEBA"
    print(f"\n🔮 Predicción: {texto}  |  Probabilidad de aprobar: {prob:.3f}")

    etiqueta = None
    if guardar:
        resp = input("¿Tienes la etiqueta real? (s/n): ").strip().lower()
        if resp == "s":
            etiqueta = pedir_int_01("Etiqueta real (1=aprueba, 0=no): ")

        registro = {
            "horas_estudio": he,
            "horas_juego": hj,
            "asistencia_pct": ap,
            "aprueba": etiqueta if etiqueta is not None else pred
        }
        data.append(registro)
        guardar_dataset(DATA_PATH, data)
        print("✅ Ejemplo agregado al dataset.")

    return data

def main():
    data = cargar_o_crear_dataset(DATA_PATH)
    df = pd.DataFrame(data)

    # Entrenar al inicio
    modelo = entrenar_modelo(df)

    while True:
        print("\n===== MENÚ =====")
        print("1) Ver todos los datos del JSON")
        print("2) Agregar ejemplo y predecir (NO guardar)")
        print("3) Agregar ejemplo, predecir y GUARDAR en JSON")
        print("4) Reentrenar modelo con datos actuales")
        print("5) Salir")
        op = input("Elige una opción: ").strip()

        if op == "1":
            ver_todos_los_datos(data)

        elif op == "2":
            _ = agregar_y_predecir(modelo, data, guardar=False)

        elif op == "3":
            data = agregar_y_predecir(modelo, data, guardar=True)

        elif op == "4":
            # reentrenar con el JSON actualizado
            df = pd.DataFrame(data)
            if {"horas_estudio", "horas_juego", "asistencia_pct", "aprueba"} - set(df.columns):
                print("⚠ El dataset no tiene todas las columnas requeridas.")
                continue
            modelo = entrenar_modelo(df)
            print("✅ Modelo reentrenado.")

        elif op == "5":
            print("¡Hasta luego!")
            break

        else:
            print("Opción no válida. Intenta de nuevo.")

if __name__ == "__main__":
    main()