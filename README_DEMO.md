# Atlas — Personal Knowledge & Reasoning Agent · application de démonstration

Application web complète (backend FastAPI + frontend) qui tourne **sur votre PC** (RTX 2050 4 Go, 16 Go de RAM).

- Les **27 documents déjà traités sur Kaggle** (Modules 1 et 2, OCR DeepSeek inclus) sont visibles et interrogeables dès le départ.
- Vous pouvez **importer de nouveaux fichiers** (PDF, PPTX, DOCX). Chaque import traverse tout le pipeline : extraction, OCR, chunking, embeddings, index, graphe et Neo4j.
- Les réponses citent **le document et la page ou diapositive** : le principe de NotebookLM, avec en plus les agents visibles en direct.

---

## 1. Ce qui tourne où

| Élément | Où | Remarque |
|---|---|---|
| Corpus des 27 documents (texte natif + DeepSeek-OCR) | **Kaggle T4×2** (déjà fait) | importé tel quel depuis `data/kaggle/` ; rien n'est recalculé |
| bge-m3 (embeddings) | **GPU du PC** (≈ 1,2 Go) | calcule les vecteurs des 636 passages au premier lancement |
| bge-reranker-v2-m3 | **CPU du PC** | la VRAM est réservée à bge-m3 et au LLM |
| Qwen2.5-3B-Instruct (LLM) | **Ollama, GPU du PC** (≈ 2,3 Go, 4 bits) | même modèle que sur Kaggle, quantifié |
| OCR des **nouveaux** documents | **CPU du PC** : RapidOCR (Tesseract en secours) | DeepSeek-OCR demande ≈ 7 Go de VRAM : impossible sur 4 Go |
| Comptes, conversations, imports, quiz | **PostgreSQL Neon** (`DATABASE_URL`) | sans `.env` : SQLite locale, affichée comme telle |
| Graphe de connaissances | NetworkX (toujours) + **Neo4j** (`NEO4J_*`) | sans `.env` : Neo4j « non configuré » (SKIP honnête) |

Si un modèle manque, l'application affiche un repli **signalé** : pastille orange dans la barre du haut, badge « mode extractif ». Rien n'est présenté comme réel s'il ne l'est pas.

## 2. Installation (une seule fois, environ 20 à 30 min, surtout des téléchargements)

1. **Python 3.11** : <https://www.python.org/downloads/> (cocher « Add python.exe to PATH »).
2. **Ollama** : <https://ollama.com/download/windows>. Le script lance ensuite `ollama pull qwen2.5:3b`.
3. **Base Neon** (facultatif mais recommandé) :
   - Créez un projet gratuit sur <https://neon.tech>.
   - Cliquez sur *Connect*, puis copiez la chaîne `postgresql://…?sslmode=require`.
4. **Neo4j AuraDB Free** (facultatif mais recommandé) :
   - Créez une instance gratuite sur <https://neo4j.com/cloud/aura-free/>.
   - Notez l'URI `neo4j+s://…`, l'identifiant et le mot de passe.
5. Double-cliquez sur **`setup_windows.bat`**. Le script :
   - installe PyTorch avec CUDA, puis les dépendances ;
   - télécharge Qwen via Ollama ;
   - crée le fichier `.env` ;
   - lance la préparation (`prepare_demo.py`).
6. Ouvrez **`.env`** avec le Bloc-notes, puis remplissez `DATABASE_URL` et `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`. Ne partagez jamais ce fichier.
7. Relancez `python prepare_demo.py` (dans l'environnement `.venv`) pour **synchroniser Neo4j**. Vous pouvez aussi cliquer sur « Synchroniser » dans l'application.

Ce que fait `prepare_demo.py` :

- il importe les résultats Kaggle ;
- il calcule les embeddings bge-m3, les index FAISS et BM25 et le graphe ;
- il **recalibre le détecteur hors corpus** avec les modèles du PC, sur le même benchmark (calibration → validation → évaluation) ;
- il pousse le graphe dans Neo4j.

Le premier passage télécharge bge-m3 et le reranker (environ 4,5 Go). Les suivants rechargent tout depuis le disque.

## 3. Lancer la démo

Double-cliquez sur **`start_demo.bat`**. Le navigateur s'ouvre sur <http://127.0.0.1:8000>. Créez un compte (onglet *Inscription*), puis connectez-vous.

> Avant de présenter, posez une première question pour « réchauffer » Ollama : le premier chargement de Qwen sur le GPU prend environ 10 s.

## 4. Les écrans

| Écran | Ce qu'on y montre |
|---|---|
| **Connexion / Inscription** | Comptes réels (mots de passe PBKDF2, jeton JWT) stockés dans Neon ; badge de la base utilisée |
| **Tableau de bord** | Chiffres du corpus, pipeline des 7 agents, résultats mesurés sur Kaggle, modèles actifs, activité |
| **Assistant** | Sources à gauche (tout le corpus, une sélection ou un seul document). Au centre, la réponse avec citations cliquables. À droite, le **raisonnement en direct** : chaque agent s'allume avec son temps et son résumé, puis la jauge hors corpus, les sources (document + page/diapo + extrait) et la vérification phrase par phrase |
| **Bibliothèque** | Les 27 documents Kaggle et vos imports, filtres par domaine et par format |
| **Document** | Points clés cités, documents liés, **mode tuteur diapo par diapo** (le LLM explique une page ou une diapositive avec citations), texte DeepSeek-OCR et tableaux, carte conceptuelle |
| **Importer** | Glisser-déposer. Le pipeline s'affiche **étape par étape avec les vrais temps** : validation → extraction → OCR → chunking → embeddings → graphe → Neo4j. Le résultat montre les documents auxquels le nouveau fichier a été relié |
| **Knowledge Graph** | 1) **Relations entre documents** (concepts partagés pondérés par leur rareté + passages similaires bge-m3) ; 2) explorateur de concepts ; 3) **base Neo4j** : état, comptes, requêtes Cypher exécutées en direct |
| **Studio** | Quiz (rédigé par Qwen à partir d'un passage cité, ou extractif), flashcards à retourner, fiche de révision exportable (PDF, DOCX, MD), comparaison de documents |
| **Évaluation** | Résultats réels du run Kaggle `20261202-210643-72de8b`, plus la recalibration faite sur le PC |
| **Système** | GPU, RAM, modèles chargés et appareil, bases, OCR léger, configuration |

## 5. Scénario conseillé (8 à 10 min)

Le détail figure dans `docs/SCENARIO_DEMO.md`.

1. **Inscription**, puis tableau de bord : « 27 documents traités sur Kaggle avec DeepSeek-OCR, 7 agents ».
2. **Assistant** : « What is grid computing? ». Montrez les agents qui s'allument, puis cliquez sur la citation 1 : on voit le document, la diapo et l'extrait.
3. « Quelle est la différence entre DDP et FSDP ? » : comparaison citée.
4. « Compare les avantages de CNN et RNN selon mes cours. » : **refus contrôlé**, la jauge hors corpus est basse.
5. **Document** « Chapitre-5OSPF », onglet *Diapo par diapo* : cliquez sur « Expliquer avec le tuteur IA ».
6. **Importer** `samples/Kubernetes_Orchestration.pdf`, puis suivez le pipeline. Ensuite, posez la question « Qu'est-ce qu'un Pod ? » sur ce document.
7. **Knowledge Graph** : relations entre documents, clic sur un lien, puis onglet **Neo4j** et requête « Documents les plus liés ».
8. **Studio** : quiz LLM sur OSPF, puis flashcards.
9. **Évaluation** : les chiffres mesurés (MRR 0,90, fidélité 0,91, 98 % de citations vers le bon document).

## 6. Dépannage

| Symptôme | Solution |
|---|---|
| Pastille « LLM : mode extractif » | Ollama n'est pas lancé ou le modèle manque : lancez `ollama serve` et `ollama pull qwen2.5:3b`, puis relancez la démo |
| Réponses lentes (plus de 40 s) | `ollama ps` doit afficher « 100% GPU ». Sinon, ajoutez `PKA_EMBEDDINGS__DEVICE=cpu` dans `.env` (bge-m3 sur CPU, toute la VRAM pour Qwen) ou utilisez `PKA_LLM__API_MODEL=qwen2.5:1.5b` |
| « Embeddings : repli LSA » | bge-m3 n'a pas pu être téléchargé ou chargé : vérifiez Internet au premier lancement, puis relancez `prepare_demo.py` |
| Neo4j injoignable | Vérifiez l'URI (`neo4j+s://…` pour AuraDB) et que l'instance AuraDB n'est pas en pause |
| Neon : erreur de connexion | La chaîne doit contenir `sslmode=require` ; elle est copiée telle quelle dans `.env` |
| Recommencer à zéro | Supprimez le dossier `artifacts/`, puis relancez `prepare_demo.py` |

## 7. Tests

`run_tests.bat` lance les tests de l'API web (inscription et connexion, permissions, chat en direct, import complet d'un PDF, isolation des imports entre utilisateurs, graphe, studio, Neo4j SKIP, statut des replis). Ces tests utilisent volontairement les replis pour aller vite. Les modèles réels ont été testés sur Kaggle (106 tests PASS).

## 8. Sécurité

- Aucun secret dans le code : `.env` (local, jamais livré) et `.env.example` (modèle vide).
- Mots de passe hachés (PBKDF2-SHA256, 240 000 itérations, sel aléatoire). Jetons JWT signés, expiration 12 h.
- Chaque utilisateur ne voit que le corpus partagé et **ses** imports, y compris dans le chat, le graphe et Neo4j.
- Neo4j : seules des requêtes Cypher **prédéfinies** sont exposées (pas de Cypher libre).
