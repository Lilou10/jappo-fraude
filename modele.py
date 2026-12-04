# modele.py · MIA 506, journée 2 · votre preparer() (étape 2) et votre predire_v2() (étape 6), rassemblés par la page du cours.
# Le service app.py (version 2) importe ce fichier : il charge l’artefact marqué production dans registre.json et répond. Il n’entraîne rien.

# ---------------- preparer() ----------------
# Votre code de la journée 1, retrouvé sur cet ordinateur. Relisez-le.
def preparer(d):
    d = d.copy()
    d["date_heure"] = pd.to_datetime(d["date_heure"])     # sur le serveur, la date arrive comme un texte
    X = pd.DataFrame(index=d.index)
    X["montant_fcfa"] = d["montant_fcfa"]
    X["nouvel_appareil"] = d["nouvel_appareil"]
    # Ajoutez ici au moins trois variables.
    X["nouveau_beneficiaire"] = d["nouveau_beneficiaire"]
    X["nuit"] = (d["date_heure"].dt.hour < 6).astype(int)
    # une colonne qui vaut 1 quand l'opération est un envoi, 0 sinon 
    X["est_envoi"] = (d["type_operation"] == "envoi").astype(int)
    # une colonne qui vaut 1 quand l'opération est un envoi, 0 sinon
    X["est_envoi"] = (d["type_operation"] == "envoi").astype(int)
  

    return X

# ---------------- le chargement et predire_v2() ----------------

import json
import joblib
import pandas as pd

VARIABLES_BRUTES = [
    "date_heure",
    "type_operation",
    "montant_fcfa",
    "solde_avant_fcfa",
    "anciennete_compte_jours",
    "nb_operations_24h",
    "nouveau_beneficiaire",
    "nouvel_appareil"
]


def charger_production(chemin_registre="registre.json"):
    """
    Lit le registre, trouve la version en production
    et charge son artefact.
    """

    with open(chemin_registre, "r", encoding="utf-8") as f:
        registre = json.load(f)

    # Trouver l'entrée dont le stade est production
    productions = [
        e for e in registre
        if e["stade"] == "production"
    ]

    if len(productions) != 1:
        raise ValueError(
            "Le registre doit contenir exactement une version en production."
        )

    entree = productions[0]

    # Charger le modèle correspondant
    return joblib.load(entree["fichier"])


# Charger le modèle de production
ART = charger_production()


def predire_v2(operation):
    """
    Vérifie les données, prépare les variables
    et prédit si une opération est frauduleuse.
    """

    # 1. Vérifier les champs obligatoires
    manquants = [
        c for c in VARIABLES_BRUTES
        if c not in operation
    ]

    if manquants:
        return {
            "erreur": "champs manquants : " + ", ".join(manquants),
            "version": ART["version"]
        }

    # 2. Préparer les variables
    X = preparer(pd.DataFrame([operation]))

    # 3. Vérifier que les variables correspondent au modèle
    if list(X.columns) != ART["variables"]:
        return {
            "erreur": "variables inattendues : " + str(list(X.columns)),
            "version": ART["version"]
        }

    # 4. Calculer la probabilité de fraude
    p = float(
        ART["modele"].predict_proba(X)[0, 1]
    )

    # 5. Prendre une décision avec le seuil enregistré
    decision = (
        "bloquer"
        if p >= ART["seuil"]
        else "accepter"
    )

    return {
        "probabilite_fraude": round(p, 3),
        "decision": decision,
        "version": ART["version"]
    }


# =====================================================
# 6. TESTER AVEC UNE OPERATION SUSPECTE
# =====================================================

suspecte = {
    "date_heure": "2026-11-20 03:12:00",
    "type_operation": "envoi",
    "montant_fcfa": 180000,
    "solde_avant_fcfa": 185000,
    "anciennete_compte_jours": 900,
    "nb_operations_24h": 6,
    "nouveau_beneficiaire": 1,
    "nouvel_appareil": 1
}

# =====================================================
# 7. TESTER AVEC UNE OPERATION ORDINAIRE
# =====================================================

ordinaire = {
    "date_heure": "2026-11-20 11:40:00",
    "type_operation": "paiement_marchand",
    "montant_fcfa": 3500,
    "solde_avant_fcfa": 42000,
    "anciennete_compte_jours": 650,
    "nb_operations_24h": 2,
    "nouveau_beneficiaire": 0,
    "nouvel_appareil": 0
}


# =====================================================
# 8. AFFICHER LES PREDICTIONS
# =====================================================

print("Opération suspecte :")
print(predire_v2(suspecte))

print("\nOpération ordinaire :")
print(predire_v2(ordinaire))


# =====================================================
# 9. TESTS DE VALIDATION
# =====================================================

assert predire_v2(suspecte)["decision"] == "bloquer"

assert predire_v2(ordinaire)["decision"] == "accepter"

assert "erreur" in predire_v2({
    "type_operation": "envoi"
})

assert predire_v2(suspecte)["version"] == ART["version"]

print(
    "\nTous les tests passent · version servie :",
    ART["version"]
)
