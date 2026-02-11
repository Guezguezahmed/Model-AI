# 🚀 Guide d'Installation - Model AI Prompt Refiner

Bienvenue ! Ce guide vous explique comment installer et tester le modèle IA de raffinement de prompts.

---

## 📋 Prérequis

- **Python 3.9+** installé sur votre machine
- **Git** installé
- **Connexion Internet** pour télécharger les dépendances
- **~2GB d'espace disque** pour les dépendances et le modèle

---

## 🔧 Étape 1 : Cloner le Repository

Ouvrez votre terminal (PowerShell sur Windows, Terminal sur Mac/Linux) et exécutez :

```bash
git clone https://github.com/Guezguezahmed/Model-AI.git
cd Model-AI
```

✅ **Vérification** : Vous devriez voir les fichiers du projet avec `dir` (Windows) ou `ls` (Mac/Linux)

---

## 📦 Étape 2 : Installer les Dépendances Python

Installez les bibliothèques nécessaires :

```bash
pip install transformers torch
```

⏱️ **Temps estimé** : 2-5 minutes (téléchargement ~500MB)

✅ **Vérification** : Exécutez `pip list | findstr transformers` - vous devriez voir `transformers` dans la liste

---

## 🤖 Étape 3 : Télécharger le Modèle Entraîné

⚠️ **IMPORTANT** : Le modèle n'est pas inclus dans Git (trop volumineux ~1GB)

### Option A : Télécharger depuis Hugging Face (Recommandé)

1. Allez sur : https://huggingface.co/Guezguezahmed/prompt-refiner-flan-t5
   *(ou demandez le lien à Ahmed)*

2. Téléchargez tous les fichiers du modèle :
   - `config.json`
   - `generation_config.json`
   - `model.safetensors`
   - `special_tokens_map.json`
   - `spiece.model`
   - `tokenizer.json`
   - `tokenizer_config.json`

3. Créez un dossier `trained_model_folder` dans le projet :
   ```bash
   mkdir trained_model_folder
   ```

4. Placez tous les fichiers téléchargés dans ce dossier

### Option B : Obtenir d'Ahmed

Demandez à Ahmed de vous partager le dossier `trained_model_folder` via :
- Google Drive
- WeTransfer
- Clé USB

Puis placez-le dans le dossier du projet.

✅ **Vérification** : Le dossier `Model-AI/trained_model_folder/` doit contenir 7 fichiers

---

## 🧪 Étape 4 : Tester le Modèle

### Lancer le Script de Test

```bash
python test_model.py
```

### Ce que Vous Allez Voir

1. **Chargement du modèle** (~10 secondes) :
   ```
   🔄 Loading model...
   Loading weights: 100%|███████████| 282/282
   ✅ Model loaded successfully!
   ```

2. **Tests automatiques** (6 exemples) :
   - 3 tests en français
   - 3 tests en anglais
   - Affichage de l'entrée et de la sortie raffinée

3. **Mode interactif** :
   ```
   💬 INTERACTIVE MODE
   Your prompt idea: _
   ```

### Tester Vos Propres Prompts

Lorsque vous voyez `Your prompt idea:`, tapez n'importe quelle demande en français ou anglais :

**Exemples :**
- `Crée un chatbot pour support client`
- `Write a blog post about AI`
- `Génère un plan de fitness`

Le modèle va transformer votre demande en un prompt structuré professionnel !

### Quitter le Mode Interactif

Tapez `quit` ou appuyez sur **Ctrl+C**

---

## 📊 Exemple de Résultat Attendu

### Entrée :
```
Crée un assistant pour apprendre le japonais
```

### Sortie :
```
[RÔLE] : Expert en créatif et éducatif
[CONTEXTE] : Création d'une aide pédagogique
[TÂCHE] : Écrire un script d'apprentissage personnalisé
[CONTRAINTES/STYLE] : Analogies, vocabulaire simple, pédagogique
[VARIABLES] : Niveau des connaissances acquises
[FORMAT DE SORTIE] : Plan d'apprentissage avec exercices détaillés
```

---

## 🆘 Dépannage

### Problème : `ModuleNotFoundError: No module named 'transformers'`

**Solution :**
```bash
pip install transformers torch
```

---

### Problème : `Error loading model: ... cannot find the file`

**Solution :** Le dossier `trained_model_folder` n'existe pas ou est vide.
- Vérifiez que le dossier existe
- Vérifiez qu'il contient bien les 7 fichiers du modèle
- Vérifiez le chemin dans `test_model.py` (ligne 10)

---

### Problème : Le modèle est très lent

**Cause :** Le modèle utilise le CPU (pas de GPU détecté)

**C'est normal !** Sur CPU :
- Chargement : ~10 secondes
- Inférence : 2-5 secondes par prompt

Sur GPU (si disponible) :
- Chargement : ~5 secondes
- Inférence : <1 seconde

---

### Problème : `CUDA out of memory` (Windows avec GPU)

**Solution :** Votre GPU n'a pas assez de mémoire

Modifiez `test_model.py` ligne 20 :
```python
# Forcer l'utilisation du CPU
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH, local_files_only=True, device_map="cpu")
```

---

## 📝 Structure du Projet

```
Model-AI/
├── README.md                           # Documentation principale
├── SETUP_GUIDE.md                      # Ce guide (en français)
├── test_model.py                       # Script de test
├── trained_model_folder/               # Modèle entraîné (à télécharger)
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors
│   ├── special_tokens_map.json
│   ├── spiece.model
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── research_and_training/
│   ├── data/raw/dataset.json          # Dataset d'entraînement (1000 exemples)
│   ├── notebooks/                      # Notebook Jupyter pour entraînement
│   └── scripts/                        # Scripts de génération et validation
└── docs/                               # Documentation supplémentaire
```

---

## ✅ Checklist Complète

Avant de tester, vérifiez :

- [ ] Python 3.9+ installé (`python --version`)
- [ ] Repository cloné (`cd Model-AI`)
- [ ] Dépendances installées (`pip list | findstr transformers`)
- [ ] Dossier `trained_model_folder` existe
- [ ] 7 fichiers dans `trained_model_folder`
- [ ] Script exécuté (`python test_model.py`)
- [ ] Modèle chargé avec succès
- [ ] Tests automatiques réussis
- [ ] Mode interactif testé

---

## 🎉 Félicitations !

Si tout fonctionne, vous pouvez maintenant :
- Tester vos propres prompts
- Intégrer le modèle dans votre application
- Explorer le code dans `test_model.py`
- Lire la documentation dans `docs/`

---

## 📞 Besoin d'Aide ?

Contactez Ahmed si vous rencontrez des problèmes !

---

## 🚀 Prochaines Étapes

Pour intégrer ce modèle dans une application :
1. Lisez `integration_plan.md` dans le dossier `.gemini/antigravity/brain/...`
2. Consultez les exemples d'intégration NestJS + Flutter
3. Déployez le modèle sur un serveur

---

**Créé par Ahmed Guezguez**  
**Modèle : FLAN-T5 Base fine-tuné sur 1000 exemples bilingues (FR/EN)**
