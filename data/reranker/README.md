# Dataset de fine-tuning du reranker MaintiDoc

## Objectif

Constituer un jeu de données annoté pour expérimenter le fine-tuning
du modèle CrossEncoder `BAAI/bge-reranker-v2-m3`.

Le modèle pré-entraîné reste inchangé.
Le modèle fine-tuné sera sauvegardé séparément.

## Sources documentaires

Document : SAN-MAN-001
Révision : 1.1

Passages canoniques autorisés :

- page_0002_table_01
- page_0002_text
- page_0003_table_01
- page_0003_text
- page_0004_table_01
- page_0004_text
- page_0005_table_01
- page_0005_text
- page_0006_table_01
- page_0006_text

Les lignes de tableaux (`table_row`) ne sont pas utilisées comme
passages indépendants par défaut afin de limiter les doublons.

La page 7 est exclue du dataset de fine-tuning.

## Format des annotations

Le fichier `annotations.jsonl` contient un objet JSON par ligne.

Champs attendus :

- query : question utilisateur.
- positive : passage pertinent.
- negative : passage non pertinent.
- positive_element_id : identifiant du passage positif.
- negative_element_id : identifiant du passage négatif.
- topic : thème de l'exemple.
- split : train ou validation.
- rationale : justification de l'annotation.

Chaque exemple doit être vérifié manuellement.

## Prévention des fuites de données

Les questions Q01 à Q24 du benchmark de retrieval ne doivent jamais
être reprises dans les annotations.

Les variantes d'une même question et les exemples utilisant le même
passage positif ne doivent pas être répartis aléatoirement entre
entraînement et validation.

Le benchmark existant reste réservé à l'évaluation finale.

## Limites

Le corpus disponible est un manuel pédagogique SAN fictif de neuf pages.

Les dix passages canoniques des pages 2 à 6 ne permettent pas, à eux
seuls, de démontrer une généralisation à d'autres infrastructures.

Les résultats du fine-tuning devront donc être présentés comme
expérimentaux et comparés au modèle pré-entraîné.

## Confidentialité et reproductibilité

Aucune donnée Qdrant n'est modifiée par cette préparation.

Le modèle original n'est pas écrasé.

Les poids du modèle fine-tuné sont conservés dans :
`models/reranker-finetuned/`
