import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.optimize import curve_fit

# 1. CHARGEMENT DES DONNÉES

print("Chargement des données météorologiques...")

try:
    # Lecture du fichier CSV
    df = pd.read_csv("strasbourg_entzheim.csv")

    # Conversion de la colonne temporelle
    df["time"] = pd.to_datetime(df["time"])

    
    print(f"Données chargées avec succès")
    print(f"Période étudiée : {df['time'].min().date()} → {df['time'].max().date()}")
    print(f"Nombre total de jours : {len(df)}")

except FileNotFoundError:
    print("❌ Erreur : fichier 'strasbourg_entzheim.csv' introuvable.")
    print("Vérifiez le chemin du fichier.")
    import sys
    sys.exit()

# 2. STATISTIQUES DESCRIPTIVES

print("\n" + "=" * 60)
print("STATISTIQUES DESCRIPTIVES DES VARIABLES")
print("=" * 60)

# Variables météorologiques analysées
variables = ["tavg", "tmin", "tmax", "prcp", "snow", "wdir", "wspd", "wpgt", "pres"]

# Extraction des données
data = df[variables].copy()

stats_par_variable = {}

for col in data.columns:
    # Suppression des valeurs manquantes
    valeurs = data[col].dropna()

    if len(valeurs) > 0:
        # Calcul des statistiques de base
        stats_par_variable[col] = {
            "Moyenne": valeurs.mean(),
            "Écart-type": valeurs.std(),
            "Minimum": valeurs.min(),
            "Maximum": valeurs.max(),
            "Couverture (%)": 100 * len(valeurs) / len(data)
        }

# Création du tableau récapitulatif
stats_df = pd.DataFrame(stats_par_variable).T

print(stats_df.round(3))

# Sauvegarde des statistiques
stats_df.to_csv("statistiques_descriptives.csv")
print("\n✓ Fichier généré : statistiques_descriptives.csv")

# ============================================================
# 3. ANALYSE DES CYCLES PAR FFT
# ============================================================

print("\n" + "=" * 60)
print("ANALYSE DES CYCLES PAR FFT")
print("=" * 60)

def analyse_fft_simple(df, col):
    """
    Réalise une analyse de Fourier simple sur une variable donnée
    afin d'identifier les cycles dominants.
    """
    # On conserve uniquement les données valides
    temp_df = df[["time", col]].dropna()

    # On impose au moins une année de données
    if len(temp_df) < 365:
        return None, None

    valeurs = temp_df[col].values
    n = len(valeurs)

    # Centrage du signal (suppression de la moyenne)
    signal = valeurs - np.mean(valeurs)

    # Calcul de la FFT
    yf = fft(signal)
    xf = fftfreq(n, d=1)  # pas de temps = 1 jour

    # On conserve uniquement les fréquences positives
    mask = xf > 0

    # Conversion fréquence → période (en jours)
    periodes = 1 / xf[mask]
    amplitudes = np.abs(yf[mask])

    return periodes, amplitudes

# Analyse des températures (variables continues)
for col in ["tavg", "tmin", "tmax"]:
    periodes, amplitudes = analyse_fft_simple(df, col)

    if periodes is not None:
        # Affichage du spectre
        plt.figure(figsize=(10, 4))
        plt.plot(periodes, amplitudes)
        plt.xscale("log")
        plt.xlabel("Période (jours)")
        plt.ylabel("Amplitude")
        plt.title(f"Spectre de Fourier – {col}")
        plt.grid(True)
        plt.savefig(f"fft_{col}.png")
        plt.show()

        # Cycle dominant
        idx_max = np.argmax(amplitudes)
        print(f"{col} : cycle dominant ≈ {periodes[idx_max]:.1f} jours")

# ============================================================
# 4. MODÉLISATION SINUSOÏDALE DU CYCLE ANNUEL (tavg)
# ============================================================

print("\n" + "=" * 60)
print("MODÉLISATION DU CYCLE ANNUEL (TEMPÉRATURE MOYENNE)")
print("=" * 60)

# Données de température moyenne
tavg_data = df[["time", "tavg"]].dropna()

dates = tavg_data["time"].values
valeurs = tavg_data["tavg"].values

# Conversion des dates en nombre de jours
jours = np.array([(pd.Timestamp(d) - pd.Timestamp(dates[0])).days for d in dates])

# Modèle sinusoïdal annuel
def modele_sinus(t, A, P, phi, C):
    """
    Modèle du cycle annuel :
    T(t) = A * sin(2πt/P + φ) + C
    """
    return A * np.sin(2 * np.pi * t / P + phi) + C

# Valeurs initiales des paramètres
p0 = [10, 365, 0, np.mean(valeurs)]

# Ajustement du modèle
params, _ = curve_fit(modele_sinus, jours, valeurs, p0=p0)
A, P, phi, C = params

print(f"✓ Modèle ajusté :")
print(f"T(t) = {A:.2f}·sin(2πt/{P:.2f} + {phi:.2f}) + {C:.2f}")

# Visualisation du modèle
plt.figure(figsize=(10, 5))
plt.scatter(jours % 365, valeurs, alpha=0.1, label="Données observées")
t_model = np.linspace(0, 365, 365)
plt.plot(t_model, modele_sinus(t_model, A, P, phi, C),
         'r', lw=3, label="Cycle annuel moyen")
plt.xlabel("Jour de l'année")
plt.ylabel("Température (°C)")
plt.title("Modélisation du cycle annuel moyen à Strasbourg")
plt.legend()
plt.grid(True)
plt.savefig("modele_annuel_tavg.png")
plt.show()

# ============================================================
# 5. ANALYSE DU BRUIT (RAPPORT SIGNAL/BRUIT)
# ============================================================

print("\n" + "=" * 60)
print("ANALYSE DU BRUIT - RAPPORT SIGNAL/BRUIT (SNR)")
print("=" * 60)

def etude_bruit_moyenne_mensuelle(df, col):
    """
    Analyse du bruit par moyenne mensuelle.
    Calcule le rapport signal/bruit (SNR) pour une variable donnée.
    """
    print(f"\n Analyse de {col}...")
    
    # Création d'un DataFrame avec index temporel
    temp_df = df[["time", col]].dropna().copy()
    temp_df = temp_df.set_index("time")

    if len(temp_df) < 60:
        print(f"   Série trop courte pour une analyse mensuelle")
        return None

    # Moyenne mensuelle (signal)
    signal_mensuel = temp_df[col].resample("ME").mean()

    # Projection journalière
    signal_mensuel_jour = signal_mensuel.reindex(temp_df.index, method="ffill")

    # Bruit résiduel
    bruit = temp_df[col] - signal_mensuel_jour

    # Visualisation
    plt.figure(figsize=(10, 4))
    plt.plot(temp_df.index, temp_df[col], alpha=0.4, label="Signal journalier")
    plt.plot(signal_mensuel.index, signal_mensuel, linewidth=2, label="Moyenne mensuelle")
    plt.legend()
    plt.xlabel("Temps")
    plt.ylabel("Température (°C)")
    plt.title(f"Séparation signal / bruit — {col}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"bruit_{col}.png", dpi=150)
    print(f"   ✓ Graphique sauvegardé : bruit_{col}.png")
    plt.show()

    # SNR
    signal_power = np.var(signal_mensuel)
    noise_power = np.var(bruit)
    snr_db = 10 * np.log10(signal_power / noise_power)

    print(f"    SNR (rapport signal/bruit) : {snr_db:.2f} dB")

    return snr_db

# Analyse pour les 3 variables de température
variables_bruit = ["tavg", "tmin", "tmax"]
resultats_snr = {}

for col in variables_bruit:
    snr = etude_bruit_moyenne_mensuelle(df, col)
    if snr is not None:
        resultats_snr[col] = snr

# Affichage récapitulatif
if resultats_snr:
    print("\n" + "=" * 60)
    print(" RÉCAPITULATIF DES SNR")
    print("=" * 60)
    for col, snr in resultats_snr.items():
        print(f"   • {col} : {snr:.2f} dB")

print("\n" + "=" * 60)
print(" ANALYSE TERMINÉE")
print("=" * 60)
print("\n Fichiers générés :")
print("   • statistiques_descriptives.csv")
print("   • fft_tavg.png, fft_tmin.png, fft_tmax.png")
print("   • modele_annuel_tavg.png")
print("   • bruit_tavg.png, bruit_tmin.png, bruit_tmax.png")