# ============================================================
# Système de recommandation de chaînes TV
# Basé sur la similarité cosinus entre chaînes
# ============================================================

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

# ============================================================
# 1️ - Jeu de données simulé
# ------------------------------------------------------------
# Chaque ligne correspond à une interaction entre un utilisateur
# et une chaîne TV, avec la durée de visionnage (watch_time_hours).
# ============================================================

data = {
    'user_id': ['U1','U1','U1','U2','U2','U3','U3','U3','U4','U4','U5','U5'],
    'channel': ['TF1','Canal+','Arte','TF1','Arte','Canal+','Netflix','Arte','TF1','Canal+','Arte','Netflix'],
    'watch_time_hours': [4,3,1,5,2,3,4,5,2,1,3,4]
}

df = pd.DataFrame(data)

# ============================================================
# 2️ - Séparation du jeu de données en Entraînement / Test
# ------------------------------------------------------------
# train_df : utilisé pour calculer la similarité entre chaînes
# test_df  : utilisé pour évaluer la qualité des recommandations
# ============================================================

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# ============================================================
# 3️ - Construction de la matrice Utilisateur / Chaîne
# ------------------------------------------------------------
# Chaque ligne = un utilisateur
# Chaque colonne = une chaîne
# Chaque cellule = le temps de visionnage (ou une note)
# ============================================================

user_channel_matrix = train_df.pivot(index='user_id',
                                     columns='channel',
                                     values='watch_time_hours').fillna(0)

# ============================================================
# 4️- Calcul de la similarité entre chaînes
# ------------------------------------------------------------
# Étape d’APPRENTISSAGE implicite :
# On "apprend" les relations entre chaînes à partir des
# comportements des utilisateurs.
# La similarité cosinus mesure l’angle entre les vecteurs de chaînes.
# ============================================================

channel_similarity = cosine_similarity(user_channel_matrix.T)
channel_similarity_df = pd.DataFrame(channel_similarity,
                                     index=user_channel_matrix.columns,
                                     columns=user_channel_matrix.columns)

# ============================================================
# 5️-Fonction de RECOMMANDATION
# ------------------------------------------------------------
# Étape d’INFÉRENCE :
# On prédit les chaînes qu’un utilisateur pourrait aimer
# en combinant :
#  - ses préférences connues (temps de visionnage)
#  - la similarité entre chaînes
# ------------------------------------------------------------
# Pour chaque chaîne non regardée :
# score = somme( similarité(chaîne connue, chaîne candidate)
#                × préférence(chaîne connue) )
# ============================================================

def recommend_channels(user_id, user_channel_matrix, channel_similarity_df, top_n=3):
    # 1. Récupère le profil de l'utilisateur
    user_vector = user_channel_matrix.loc[user_id]
    
    # 2. Liste des chaînes déjà regardées
    watched = user_vector[user_vector > 0].index.tolist()
    
    # 3. Initialisation des scores prédits pour chaque chaîne
    scores = pd.Series(0, index=channel_similarity_df.columns)
    
    # 4. INFÉRENCE : estimation des préférences sur les chaînes non vues
    for channel in watched:
        # Pondère la similarité par la préférence (heures regardées)
        scores += user_vector[channel] * channel_similarity_df[channel]
    
    # 5. Exclut les chaînes déjà vues
    scores = scores.drop(labels=watched)
    
    # 6. Trie les chaînes par score décroissant
    return scores.sort_values(ascending=False).head(top_n)

# ============================================================
#6- Exemple d’utilisation du modèle
# ------------------------------------------------------------
# On génère les recommandations pour un utilisateur existant.
# ============================================================

print("Chaînes recommandées pour U2 :")
print(recommend_channels('U2', user_channel_matrix, channel_similarity_df))

# ============================================================
# 7️-Évaluation simple du modèle
# ------------------------------------------------------------
# On compare les recommandations du modèle (inférées)
# aux vraies chaînes présentes dans le jeu de test.
# Ici, on calcule une mesure d’accuracy “maison” :
# proportion de chaînes test réellement recommandées.
# ============================================================

hits = 0
total = 0

for user in test_df['user_id'].unique():
    if user in user_channel_matrix.index:
        recs = recommend_channels(user, user_channel_matrix, channel_similarity_df, top_n=2).index
        true_channels = test_df[test_df['user_id']==user]['channel'].values
        hits += len(set(recs) & set(true_channels))
        total += len(true_channels)

accuracy = hits / total
print(f"\n Accuracy du système de recommandation : {accuracy:.2f}")
