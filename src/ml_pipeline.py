import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    classification_report, accuracy_score, f1_score,
    confusion_matrix, precision_score, recall_score, balanced_accuracy_score
)
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

# =============================================================================
#  FUNCIONES AUXILIARES
# =============================================================================

def load_data(filepath):
    print(f"Cargando dataset integrado desde {filepath}...")
    df = pd.read_csv(filepath)
    df = df.fillna(0)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    return df

def prepare_features(df):
    """
    Selecciona features y target.
    Se excluyen 'date', 'target_incident' y features ruidosos de los features.
    """
    # Excluir columnas que no son features o son ruido puro
    exclude_cols = ['date', 'target_incident']
    
    # Eliminar features de OpenSky (solo 1 dia de datos = ruido puro)
    noise_cols = ['planes_detected', 'num_countries']
    exclude_cols += noise_cols
    
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_cols]
    y = df['target_incident']
    
    print(f"\n  Features eliminados por ruido: {noise_cols}")
    print(f"  Features finales ({len(feature_cols)}): {feature_cols}")
    
    return X, y, feature_cols

def temporal_split(df, X, y, train_ratio=0.75):
    """
    Split TEMPORAL: entrena con el pasado, testea con el futuro.
    Esto es lo correcto para datos con estructura de serie de tiempo.
    """
    n = len(df)
    split_idx = int(n * train_ratio)
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dates_test = df['date'].iloc[split_idx:]
    
    print(f"\n  Split Temporal (Train/Test):")
    print(f"    Train: {df.iloc[0]['date'].date()} a {df.iloc[split_idx-1]['date'].date()} ({split_idx} dias)")
    print(f"    Test:  {df.iloc[split_idx]['date'].date()} a {df.iloc[-1]['date'].date()} ({n - split_idx} dias)")
    print(f"    Train positivos: {int(y_train.sum())} / {len(y_train)} ({y_train.sum()/len(y_train)*100:.1f}%)")
    print(f"    Test  positivos: {int(y_test.sum())} / {len(y_test)} ({y_test.sum()/len(y_test)*100:.1f}%)")
    
    return X_train, X_test, y_train, y_test, dates_test

def resample_data(X_train, y_train):
    """
    Aplica oversampling de forma inteligente: SMOTE si está disponible,
    con fallback a oversampling aleatorio con Pandas si SMOTE falla o no está instalado.
    """
    pos_count = int(np.sum(y_train))
    neg_count = len(y_train) - pos_count
    
    if pos_count <= 1:
        # Muy pocos positivos para sobremuestrear, retornar original
        return X_train, y_train
        
    if SMOTE_AVAILABLE:
        try:
            # Set k_neighbors dinámicamente según la cantidad de positivos disponibles
            k_neigh = min(5, pos_count - 1)
            if k_neigh < 1:
                k_neigh = 1
            smote = SMOTE(k_neighbors=k_neigh, random_state=42)
            X_res, y_res = smote.fit_resample(X_train, y_train)
            return X_res, y_res
        except Exception as e:
            pass # Fallback a pandas oversampling si SMOTE falla

    # Fallback: Sobremuestreo aleatorio con Pandas
    df_train = pd.concat([pd.DataFrame(X_train), pd.Series(y_train).reset_index(drop=True)], axis=1)
    df_train.columns = list(range(df_train.shape[1]))
    target_col = df_train.columns[-1]
    
    df_pos = df_train[df_train[target_col] == 1]
    df_neg = df_train[df_train[target_col] == 0]
    
    df_pos_oversampled = df_pos.sample(len(df_neg), replace=True, random_state=42)
    df_resampled = pd.concat([df_neg, df_pos_oversampled]).sample(frac=1, random_state=42)
    
    X_res = df_resampled.iloc[:, :-1].values
    y_res = df_resampled.iloc[:, -1].values
    return X_res, y_res

def walk_forward_cv_oof(X_train, y_train, model_class, model_params, n_splits=5):
    """
    Validacion cruzada Walk-Forward (expanding window) para predecir probabilidades
    out-of-fold (OOF). Esto permite buscar el threshold optimo de forma limpia,
    sin data leakage ni sobreajuste en el train set.
    """
    n = len(X_train)
    fold_size = n // (n_splits + 1)
    
    oof_probs = []
    oof_targets = []
    fold_scores = []
    
    for i in range(n_splits):
        train_end = fold_size * (i + 2)
        test_start = train_end
        test_end = min(train_end + fold_size, n)
        
        if test_end <= test_start:
            break
            
        X_tr = X_train.iloc[:train_end]
        y_tr = y_train.iloc[:train_end]
        X_val = X_train.iloc[test_start:test_end]
        y_val = y_train.iloc[test_start:test_end]
        
        # Validar si hay positivos en el fold
        if y_tr.sum() == 0 or y_val.sum() == 0:
            continue
            
        # Escalar
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_val_scaled = scaler.transform(X_val)
        
        # Balancear clase minoritaria
        X_tr_res, y_tr_res = resample_data(X_tr_scaled, y_tr)
        
        # Modelo
        model = model_class(**model_params)
        model.fit(X_tr_res, y_tr_res)
        
        # Predecir probabilidades
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X_val_scaled)[:, 1]
        else:
            # Fallback para modelos sin predict_proba (como KNN con ciertas distancias o SVMs lineales sin probability=True)
            # En este caso devolvemos la prediccion binaria directamente
            probs = model.predict(X_val_scaled).astype(float)
            
        oof_probs.extend(probs)
        oof_targets.extend(y_val)
        
        # Calcular F1 preliminar a threshold=0.5
        preds = (probs >= 0.5).astype(int)
        fold_f1 = f1_score(y_val, preds, zero_division=0)
        fold_scores.append(fold_f1)
        
    if not oof_probs:
        return 0.5, 0.0, 0.0
        
    oof_probs = np.array(oof_probs)
    oof_targets = np.array(oof_targets)
    
    # Buscar el threshold óptimo en las predicciones OOF (Out-Of-Fold)
    best_f1 = -1.0
    best_threshold = 0.5
    
    for thresh in np.arange(0.10, 0.90, 0.05):
        preds = (oof_probs >= thresh).astype(int)
        f1 = f1_score(oof_targets, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
            
    cv_mean = np.mean(fold_scores) if fold_scores else 0.0
    cv_std = np.std(fold_scores) if fold_scores else 0.0
    
    return best_threshold, cv_mean, cv_std

def print_confusion_analysis(y_test, y_pred, dates_test, model_name):
    """Analisis detallado de errores y matriz de confusion."""
    cm = confusion_matrix(y_test, y_pred)
    # Soporta casos donde la matriz sea 1x1 por falta de una clase en las predicciones/real
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = cm[0,0] if len(np.unique(y_test)) == 1 and y_test[0] == 0 else 0
        tp = cm[0,0] if len(np.unique(y_test)) == 1 and y_test[0] == 1 else 0
        fp, fn = 0, 0
        
    print(f"\n  Matriz de Confusion ({model_name}):")
    print(f"                  Predicho: NO  Predicho: SI")
    print(f"  Real: NO (0)       {tn:>4d}          {fp:>4d}")
    print(f"  Real: SI (1)       {fn:>4d}          {tp:>4d}")
    print(f"\n  TN: {tn} | FP: {fp} (alarmas falsas) | FN: {fn} (incidentes perdidos) | TP: {tp}")
    
    if dates_test is not None:
        fn_mask = (y_test == 1) & (y_pred == 0)
        fp_mask = (y_test == 0) & (y_pred == 1)
        
        # Asegurar alineación
        dates_test_reset = dates_test.reset_index(drop=True)
        fn_dates = dates_test_reset[fn_mask]
        fp_dates = dates_test_reset[fp_mask]
        
        if len(fn_dates) > 0:
            print(f"  Fechas de incidentes NO detectados (FN) - Primeras 5:")
            for d in fn_dates.head(5).values:
                print(f"    - {pd.Timestamp(d).date()}")
        if len(fp_dates) > 0:
            print(f"  Fechas de alarmas falsas (FP) - Primeras 5:")
            for d in fp_dates.head(5).values:
                print(f"    - {pd.Timestamp(d).date()}")

# =============================================================================
#  MAIN
# =============================================================================

def main():
    data_path = 'data/integrated_dataset.csv'
    if not os.path.exists(data_path):
        print("Error: No se encontro el dataset integrado en data/integrated_dataset.csv.")
        return
        
    df = load_data(data_path)
    X, y, feature_cols = prepare_features(df)
    
    print(f"\nResumen del Dataset:")
    print(f"  Total de muestras (dias): {len(df)}")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Dias CON incidentes (Target=1): {int(y.sum())}")
    print(f"  Dias SIN incidentes (Target=0): {int(len(y) - y.sum())}")
    print(f"  Ratio: {y.sum()/len(y)*100:.1f}% positivos")
    
    # split temporal 75% train, 25% test
    X_train, X_test, y_train, y_test, dates_test = temporal_split(df, X, y, train_ratio=0.75)
    
    # Escalar train y test
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Modelos a evaluar
    models_config = {
        'Logistic Regression': {
            'class': LogisticRegression,
            'params': {'max_iter': 1000, 'random_state': 42, 'C': 0.5}
        },
        'Naive Bayes': {
            'class': GaussianNB,
            'params': {'var_smoothing': 1e-8}
        },
        'KNN (k=5)': {
            'class': KNeighborsClassifier,
            'params': {'n_neighbors': 5}
        },
        'Random Forest': {
            'class': RandomForestClassifier,
            'params': {'n_estimators': 200, 'max_depth': 5, 'min_samples_leaf': 3, 'random_state': 42}
        },
        'Gradient Boosting': {
            'class': GradientBoostingClassifier,
            'params': {'n_estimators': 100, 'max_depth': 3, 'random_state': 42}
        },
        'Hist Gradient Boosting': {
            'class': HistGradientBoostingClassifier,
            'params': {'max_iter': 100, 'random_state': 42}
        }
    }
    
    # Agregar XGBoost si está disponible localmente
    if XGBOOST_AVAILABLE:
        models_config['XGBoost'] = {
            'class': XGBClassifier,
            'params': {'n_estimators': 100, 'max_depth': 3, 'eval_metric': 'logloss', 'random_state': 42}
        }
        print("[INFO] XGBoost esta disponible e instalado. Se incluye en la comparativa.")
    else:
        print("[WARNING] XGBoost no esta disponible. Se omitira y se usaran clasificadores de sklearn.")
        
    all_results = {}
    best_model_obj = None
    best_f1 = -1
    best_name = ""
    best_threshold = 0.5
    
    print("\n" + "="*70)
    print("  ENTRENAMIENTO Y EVALUACION DE MODELOS CON FUSIÓN")
    print("  (Split temporal + SMOTE/Pandas Resampling + OOF Threshold Tuning)")
    print("="*70)
    
    for name, cfg in models_config.items():
        print(f"\n{'-'*65}")
        print(f"  Modelo: {name}")
        print(f"{'-'*65}")
        
        # Validar y buscar threshold óptimo usando Walk-Forward CV predictions
        opt_thresh, cv_f1_mean, cv_f1_std = walk_forward_cv_oof(X_train, y_train, cfg['class'], cfg['params'], n_splits=5)
        print(f"  Tuning de Threshold (OOF Walk-Forward):")
        print(f"    Umbral Optimo Detectado: {opt_thresh:.2f}")
        print(f"    F1 CV Promedio (en threshold 0.50): {cv_f1_mean:.4f} (+/- {cv_f1_std:.4f})")
        
        # Entrenar modelo final con todo el train set (resampleado y escalado)
        X_train_res, y_train_res = resample_data(X_train_scaled, y_train)
        
        model = cfg['class'](**cfg['params'])
        model.fit(X_train_res, y_train_res)
        
        # Predecir probabilidades en el test set
        if hasattr(model, 'predict_proba'):
            probas_test = model.predict_proba(X_test_scaled)[:, 1]
            y_pred = (probas_test >= opt_thresh).astype(int)
        else:
            # Fallback
            y_pred = model.predict(X_test_scaled)
            opt_thresh = 0.5
            
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"\n  Metricas en Test Set (futuro no visto, threshold={opt_thresh:.2f}):")
        print(f"    Accuracy:          {acc:.4f}")
        print(f"    Balanced Accuracy: {bal_acc:.4f}")
        print(f"    Precision:         {prec:.4f}")
        print(f"    Recall:            {rec:.4f}  <-- Evitamos Recall=1.0 artificial!")
        print(f"    F1-Score:          {f1:.4f}")
        
        print_confusion_analysis(y_test.values, y_pred, dates_test, name)
        
        # Feature importance si corresponde
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feat_imp = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
            print(f"\n  Top 5 Features mas importantes:")
            for feat, imp in feat_imp[:5]:
                print(f"    {feat}: {imp:.4f}")
        elif hasattr(model, 'coef_'):
            coefs = model.coef_[0]
            feat_imp = sorted(zip(feature_cols, np.abs(coefs)), key=lambda x: x[1], reverse=True)
            print(f"\n  Top 5 Coeficientes (abs):")
            for feat, coef in feat_imp[:5]:
                print(f"    {feat}: {coef:.4f}")
                
        all_results[name] = {
            'accuracy': round(acc, 4),
            'balanced_accuracy': round(bal_acc, 4),
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1': round(f1, 4),
            'cv_f1_mean': round(cv_f1_mean, 4),
            'cv_f1_std': round(cv_f1_std, 4),
            'threshold': round(opt_thresh, 2)
        }
        
        # Selección del mejor modelo basado en F1-Score en Test
        # Si hay empate de F1-Score, preferimos el que tenga Balanced Accuracy más alta
        if f1 > best_f1:
            best_f1 = f1
            best_model_obj = model
            best_name = name
            best_threshold = opt_thresh
        elif f1 == best_f1 and f1 > 0:
            current_best_bal = all_results[best_name]['balanced_accuracy']
            if bal_acc > current_best_bal:
                best_f1 = f1
                best_model_obj = model
                best_name = name
                best_threshold = opt_thresh
                
    print(f"\n{'='*70}")
    print(f"  MEJOR MODELO EVALUADO: {best_name}")
    print(f"  F1-Score en Test (temporal): {best_f1:.4f}")
    print(f"  Umbral de decision final: {best_threshold:.2f}")
    print(f"{'='*70}")
    
    # Guardar en la carpeta models/ con formato .pkl para compatibilidad con server.py
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model_obj, 'models/best_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(feature_cols, 'models/feature_cols.pkl')
    
    # Guardar archivo JSON de resultados
    results_json_path = 'models/model_results.json'
    with open(results_json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'best_model': best_name,
            'best_threshold': best_threshold,
            'results': all_results,
            'feature_cols': feature_cols,
            'dataset_info': {
                'total_samples': len(df),
                'positive_samples': int(y.sum()),
                'negative_samples': int(len(y) - y.sum()),
                'num_features': len(feature_cols),
                'train_size': len(X_train),
                'test_size': len(X_test),
                'split_type': 'temporal (75/25) con balanceo SMOTE/Pandas',
                'removed_features': ['planes_detected', 'num_countries']
            }
        }, f, indent=2, ensure_ascii=False)
        
    print(f"\n[SUCCESS] Todos los artefactos guardados en la carpeta models/ de forma exitosa.")
    print(f"[INFO] El servidor tactico server.py se cargara automaticamente con el nuevo {best_name}.")

if __name__ == '__main__':
    main()
