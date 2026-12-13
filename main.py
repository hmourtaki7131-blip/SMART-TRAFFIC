# ==========================================================
# PROJET : SMART TRAFFIC
# PREDICTION DES EMBOUTEILLAGES AVEC MACHINE LEARNING
# ==========================================================

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ----------------------------------------------------------
# PARTIE 1 : CONFIGURATION
# ----------------------------------------------------------

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "smart_mobility_dataset.csv"
OUTPUT_DIR = BASE_DIR / "smart_traffic_results"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("                 PROJET SMART TRAFFIC")
print("       PREDICTION DES EMBOUTEILLAGES AVEC IA")
print("=" * 65)

# ----------------------------------------------------------
# PARTIE 2 : CHARGEMENT DU DATASET
# ----------------------------------------------------------

print("\n===== ETAPE 1 : CHARGEMENT DU DATASET =====")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        "Le fichier smart_mobility_dataset.csv est introuvable. "
        "Placez-le dans le meme dossier que main.py."
    )

df = pd.read_csv(DATA_FILE)

required_columns = [
    "Timestamp", "Latitude", "Longitude", "Vehicle_Count",
    "Traffic_Speed_kmh", "Road_Occupancy_%",
    "Traffic_Light_State", "Weather_Condition",
    "Accident_Report", "Ride_Sharing_Demand",
    "Parking_Availability", "Traffic_Condition"
]

missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    raise ValueError(f"Colonnes manquantes dans le dataset : {missing_columns}")

print("Dataset charge avec succes !")
print("\nApercu :")
print(df.head())
print("\nDimensions initiales :", df.shape)

# ----------------------------------------------------------
# PARTIE 3 : EXPLORATION DES DONNEES
# ----------------------------------------------------------

print("\n===== ETAPE 2 : EXPLORATION DES DONNEES =====")

print("\nInformations generales :")
df.info()

print("\nValeurs manquantes :")
print(df.isnull().sum())

print("\nNombre de doublons :", df.duplicated().sum())

print("\nStatistiques descriptives :")
print(df.describe(include="all"))

# ----------------------------------------------------------
# PARTIE 4 : PRETRAITEMENT
# ----------------------------------------------------------

print("\n===== ETAPE 3 : PRETRAITEMENT DES DONNEES =====")

df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
df = df.dropna(subset=["Timestamp", "Vehicle_Count", "Traffic_Condition"])
df = df.drop_duplicates()
df = df.sort_values("Timestamp").reset_index(drop=True)

df["Traffic_Condition"] = df["Traffic_Condition"].astype(str).str.strip().str.title()

df["Hour"] = df["Timestamp"].dt.hour
df["Day"] = df["Timestamp"].dt.day
df["Month"] = df["Timestamp"].dt.month
df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

print("\nNouvelles variables temporelles :")
print(df[["Timestamp", "Hour", "Day", "Month", "DayOfWeek"]].head())
print("\nDimensions apres nettoyage :", df.shape)

# ----------------------------------------------------------
# PARTIE 5 : ANALYSE EXPLORATOIRE (EDA)
# Les graphiques sont sauvegardes dans le dossier results.
# Ils ne bloquent donc pas l'execution du programme.
# ----------------------------------------------------------

print("\n===== ETAPE 4 : ANALYSE EXPLORATOIRE (EDA) =====")

plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="Vehicle_Count", bins=30, kde=True)
plt.title("Distribution du nombre de vehicules")
plt.xlabel("Nombre de vehicules")
plt.ylabel("Frequence")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_distribution_vehicules.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Traffic_Condition", order=["Low", "Medium", "High"])
plt.title("Repartition des conditions de trafic")
plt.xlabel("Niveau de trafic")
plt.ylabel("Nombre d'observations")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_conditions_trafic.png")
plt.close()

traffic_by_hour = df.groupby("Hour")["Vehicle_Count"].mean()
plt.figure(figsize=(10, 5))
traffic_by_hour.plot(kind="line", marker="o")
plt.title("Trafic moyen par heure")
plt.xlabel("Heure")
plt.ylabel("Nombre moyen de vehicules")
plt.xticks(range(24))
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_trafic_par_heure.png")
plt.close()

plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=df,
    x="Traffic_Speed_kmh",
    y="Vehicle_Count",
    hue="Traffic_Condition",
    alpha=0.6
)
plt.title("Relation entre vitesse et nombre de vehicules")
plt.xlabel("Vitesse (km/h)")
plt.ylabel("Nombre de vehicules")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_vitesse_vehicules.png")
plt.close()

numeric_df = df.select_dtypes(include="number")
plt.figure(figsize=(13, 9))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Matrice de correlation")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_matrice_correlation.png")
plt.close()

print("Les 5 graphiques EDA ont ete enregistres dans smart_traffic_results.")

# ----------------------------------------------------------
# PARTIE 6 : PREPARATION DES VARIABLES
# ----------------------------------------------------------

print("\n===== ETAPE 5 : PREPARATION MACHINE LEARNING =====")

# Variables communes aux deux taches.
# Traffic_Condition est la cible de classification, donc elle
# ne doit jamais etre incluse dans les variables explicatives.
features = [
    "Hour", "Day", "Month", "DayOfWeek",
    "Latitude", "Longitude",
    "Traffic_Light_State", "Weather_Condition",
    "Accident_Report", "Ride_Sharing_Demand",
    "Parking_Availability"
]

numeric_features = [
    "Hour", "Day", "Month", "DayOfWeek",
    "Latitude", "Longitude",
    "Accident_Report", "Ride_Sharing_Demand",
    "Parking_Availability"
]

categorical_features = [
    "Traffic_Light_State",
    "Weather_Condition"
]

X = df[features].copy()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ----------------------------------------------------------
# PARTIE 7 : DIVISION CHRONOLOGIQUE TRAIN / TEST
# ----------------------------------------------------------

print("\n===== ETAPE 6 : DIVISION TRAIN / TEST =====")

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

print("Donnees d'entrainement :", len(X_train))
print("Donnees de test :", len(X_test))

# ----------------------------------------------------------
# PARTIE 8 : REGRESSION - PREDICTION DU NOMBRE DE VEHICULES
# ----------------------------------------------------------

print("\n===== ETAPE 7 : REGRESSION =====")

y_train_reg = df["Vehicle_Count"].iloc[:split_index]
y_test_reg = df["Vehicle_Count"].iloc[split_index:]

regression_models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
}

regression_results = []
regression_predictions = {}
trained_regression_models = {}

for name, model in regression_models.items():
    print(f"\nEntrainement du modele : {name}")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train_reg)
    y_pred = pipeline.predict(X_test)

    regression_predictions[name] = y_pred
    trained_regression_models[name] = pipeline

    mae = mean_absolute_error(y_test_reg, y_pred)
    mse = mean_squared_error(y_test_reg, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_reg, y_pred)

    regression_results.append({
        "Modele": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

    print("MAE :", round(mae, 2))
    print("MSE :", round(mse, 2))
    print("RMSE :", round(rmse, 2))
    print("R2 :", round(r2, 4))

regression_results_df = pd.DataFrame(regression_results)
regression_results_df.to_csv(
    OUTPUT_DIR / "regression_metrics.csv", index=False
)

print("\nComparaison des modeles de regression :")
print(regression_results_df.to_string(index=False))

best_regression_name = regression_results_df.loc[
    regression_results_df["RMSE"].idxmin(), "Modele"
]
best_regression_model = trained_regression_models[best_regression_name]
best_regression_predictions = regression_predictions[best_regression_name]

joblib.dump(
    best_regression_model,
    OUTPUT_DIR / "best_regression_model.joblib"
)

plt.figure(figsize=(10, 5))
sns.barplot(data=regression_results_df, x="Modele", y="RMSE")
plt.title("Comparaison des modeles - RMSE")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "06_comparaison_regression.png")
plt.close()

comparison = pd.DataFrame({
    "Valeurs reelles": y_test_reg.values[:20],
    "Valeurs predites": np.round(best_regression_predictions[:20], 2)
})
print("\n20 premieres predictions de regression :")
print(comparison.to_string(index=False))

plt.figure(figsize=(12, 5))
plt.plot(y_test_reg.values[:100], label="Valeurs reelles")
plt.plot(best_regression_predictions[:100], label="Valeurs predites")
plt.title("Valeurs reelles vs valeurs predites")
plt.xlabel("Observations")
plt.ylabel("Nombre de vehicules")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "07_reel_vs_predit.png")
plt.close()

print("\nMeilleur modele de regression :", best_regression_name)

# ----------------------------------------------------------
# PARTIE 9 : CLASSIFICATION REELLE DU NIVEAU DE CONGESTION
# ----------------------------------------------------------

print("\n===== ETAPE 8 : CLASSIFICATION DE LA CONGESTION =====")

y_train_class = df["Traffic_Condition"].iloc[:split_index]
y_test_class = df["Traffic_Condition"].iloc[split_index:]

class_labels = ["Low", "Medium", "High"]

print("\nRepartition des classes dans le dataset :")
print(df["Traffic_Condition"].value_counts())

classifier = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

classification_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", classifier)
])

print("\nEntrainement du Random Forest Classifier...")
classification_pipeline.fit(X_train, y_train_class)

class_predictions = classification_pipeline.predict(X_test)

joblib.dump(
    classification_pipeline,
    OUTPUT_DIR / "classification_model.joblib"
)

# ----------------------------------------------------------
# PARTIE 10 : EVALUATION DE LA CLASSIFICATION
# ----------------------------------------------------------

print("\n===== ETAPE 9 : EVALUATION DE LA CLASSIFICATION =====")

accuracy = accuracy_score(y_test_class, class_predictions)
print("\nAccuracy :", round(accuracy * 100, 2), "%")

print("\nRapport de classification :")
report_text = classification_report(
    y_test_class,
    class_predictions,
    labels=class_labels,
    zero_division=0
)
print(report_text)

report_dict = classification_report(
    y_test_class,
    class_predictions,
    labels=class_labels,
    output_dict=True,
    zero_division=0
)
pd.DataFrame(report_dict).transpose().to_csv(
    OUTPUT_DIR / "classification_report.csv"
)

matrix = confusion_matrix(
    y_test_class,
    class_predictions,
    labels=class_labels
)

plt.figure(figsize=(7, 5))
sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)
plt.title("Matrice de confusion - Classification")
plt.xlabel("Niveau predit")
plt.ylabel("Niveau reel")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "08_matrice_confusion.png")
plt.close()

classification_results = pd.DataFrame({
    "Niveau reel": y_test_class.values[:30],
    "Niveau predit": class_predictions[:30]
})
print("\nExemples de classification :")
print(classification_results.to_string(index=False))

# ----------------------------------------------------------
# PARTIE 11 : SAUVEGARDE DES RESULTATS POUR LE DASHBOARD
# ----------------------------------------------------------

dashboard_data = df.copy()
dashboard_data.to_csv(OUTPUT_DIR / "cleaned_traffic_data.csv", index=False)

summary = {
    "Nombre_observations": int(len(df)),
    "Meilleur_modele_regression": best_regression_name,
    "Accuracy_classification": float(accuracy),
    "Date_debut": str(df["Timestamp"].min()),
    "Date_fin": str(df["Timestamp"].max())
}
pd.Series(summary).to_json(OUTPUT_DIR / "project_summary.json", force_ascii=False)

# ----------------------------------------------------------
# PARTIE 12 : FIN DU PROGRAMME
# ----------------------------------------------------------

print("\n" + "=" * 65)
print("          PROJET SMART TRAFFIC TERMINE AVEC SUCCES !")
print("=" * 65)
print("\nMeilleur modele de regression :", best_regression_name)
print("Accuracy classification :", round(accuracy * 100, 2), "%")
print("\nFichiers et graphiques sauvegardes dans :")
print(OUTPUT_DIR)
print("\nVous pouvez maintenant lancer le dashboard avec Streamlit.")
print("Commande : streamlit run dashboard.py")
print("\nMerci !")
