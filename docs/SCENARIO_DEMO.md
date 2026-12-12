# Scénario de démonstration (8–10 minutes)

> Préparation 5 min avant : `start_demo.bat`, connexion, puis une question quelconque pour charger Qwen sur le GPU.
> Gardez `samples/Kubernetes_Orchestration.pdf` à portée de main.

## 1. Introduction — écran de connexion (30 s)
- « Atlas est un agent de connaissances personnel : il lit mes cours, construit un graphe de connaissances et répond
  en citant le document et la page exacts. »
- Montrer le badge **PostgreSQL Neon** sous le formulaire → créer le compte (onglet Inscription).

## 2. Tableau de bord (1 min)
- 27 documents (cloud, deep learning, réseaux, programmation C, gestion de projet) traités sur **Kaggle T4×2** :
  extraction native + **DeepSeek-OCR** sur 486 images/pages.
- Le **pipeline des 7 agents** (LangGraph) : Supervisor → Research → Reranking & contrôle → Knowledge Graph →
  Reasoning → Writer → Verification.
- Les **résultats mesurés** (pas déclarés) : MRR 0,90, fidélité 0,91, 98 % des citations vers le bon document.

## 3. Assistant — le cœur (3 min)
1. **« What is grid computing? »** (toutes les sources)
   - à droite, chaque agent s'allume en direct avec son temps ;
   - cliquer sur la citation **1** → carte source : document, diapositive, extrait, badge OCR le cas échéant ;
   - badge **Vérifiée** : chaque phrase est contrôlée contre les sources.
2. **« Quelle est la différence entre DDP et FSDP ? »** → l'intention « comparaison » est détectée, réponse structurée.
3. **« Compare les avantages de CNN et RNN selon mes cours. »** → **refus contrôlé** : jauge « hors corpus » basse.
   Message clé : *l'agent préfère dire « ce n'est pas dans vos documents » plutôt qu'inventer.*
4. (option) Décocher tout, cocher **NAT-PAT** → « Quel est le lien entre NAT et PAT ? » → mode **document**.

## 4. Document & tuteur (1 min)
- Bibliothèque → **Chapitre-5OSPF** → onglet *Diapo par diapo* → diapo 3 → **Expliquer avec le tuteur IA**.
- Onglet **OCR & tableaux** : texte reconnu par DeepSeek-OCR sur Kaggle.
- Onglet **Carte conceptuelle** : concepts et co-occurrences du document.

## 5. Import d'un nouveau document (1 min 30)
- Importer → glisser `Kubernetes_Orchestration.pdf`.
- Commenter les étapes réelles : validation → extraction M1 → routage OCR → chunking M2 → embeddings bge-m3 → graphe →
  Neo4j. Le résultat indique à quels documents du corpus il a été **relié automatiquement** (Cloud : PaaS, Azure…).
- **Interroger ce document** → « Qu'est-ce qu'un Pod ? » → citation « page 2 » du nouveau PDF.

## 6. Knowledge Graph & Neo4j (1 min 30)
- **Relations entre documents** : bulles = documents, liens = concepts partagés (pondérés par leur rareté) et passages
  sémantiquement proches (bge-m3). Cliquer sur un lien → concepts communs → « Comparer ces deux documents ».
- Onglet **Base Neo4j** : état de la base (nœuds, relations), requête « Documents les plus liés
  (SHARES_CONCEPTS_WITH) » exécutée en direct, la requête Cypher est affichée.

## 7. Studio (1 min)
- Quiz **rédigé par le LLM** sur OSPF : chaque question vient d'un passage cité ; score et confettis.
- Flashcards à retourner ; fiche de révision exportée en PDF.

## 8. Évaluation & honnêteté (30 s)
- Écran **Évaluation** : run Kaggle, MRR par méthode (le reranking fait passer de 0,79 à 0,90), scénarios E2E 7/8
  (Neo4j SKIP sur Kaggle faute d'identifiants), 106 tests PASS.
- Limites assumées : Qwen 3B peut commettre de petites erreurs factuelles ; en mode document, 58 % de refus quand la
  réponse est dans un autre document ; DeepSeek-OCR non exécutable sur 4 Go (OCR léger pour les nouveaux imports).

## Questions de secours (vérifiées sur le run Kaggle)
- « Quelle est la métrique utilisée par RIP ? » (doc Chapitre-4_RIP)
- « Quand une tâche est-elle dite critique ? » (doc Séance-3, gestion de projet)
- « What is scaled dot-product attention? » (ch5_transformers)
- À éviter : « Explique le multi-head attention » (refus à tort observé sur Kaggle).
