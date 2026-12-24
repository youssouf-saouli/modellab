# Guide d'installation (pour débutants)

[English](INSTALL.md) · **Français**

> Vous voulez juste tester les modèles ? Utilisez la **démo en ligne** (lien en haut du [README](../README.fr.md)) — rien à installer.
> Vous voulez lire ou exécuter un notebook ? Cliquez sur son badge **Open in Colab** — il tourne dans le cloud de Google.

Suivez les étapes ci-dessous seulement si vous voulez tout avoir sur votre ordinateur.

## 1. Installer Python (une seule fois)

1. Allez sur https://www.python.org/downloads/ et téléchargez **Python 3.12**.
2. Windows : pendant l'installation **cochez « Add python.exe to PATH »**, puis *Install Now*.
3. Vérifiez : ouvrez un terminal (Windows : touche `Win`, tapez `cmd`, Entrée) et tapez `python --version`. Vous devez voir `Python 3.12.x`.

## 2. Télécharger le projet

- Le plus simple : sur la page GitHub, bouton vert **Code** → **Download ZIP**, puis dézippez.
- Ou avec Git : `git clone https://github.com/youssouf-saouli/modellab.git`

## 3. Lancer l'application

| Système | Que faire |
|---------|-----------|
| Windows | Ouvrez le dossier et **double-cliquez sur `scripts\run.bat`** |
| macOS / Linux | Ouvrez un terminal dans le dossier et lancez `scripts/run.sh` |

Rien n'est installé : le site tourne dans votre navigateur. Il s'ouvre sur **http://localhost:8000** et a besoin d'internet pour charger ses bibliothèques. Pour arrêter, fermez la fenêtre noire (ou `Ctrl+C`).

## 4. Ouvrir les notebooks en local

Le premier lancement crée un environnement privé (`.venv`) et installe les bibliothèques (environ 3 Go, à cause de TensorFlow et PyTorch).

- Windows : dans un terminal ouvert dans le dossier, `scripts\run.bat notebooks`
- macOS / Linux : `scripts/run.sh notebooks`

Jupyter s'ouvre dans le navigateur ; cliquez sur un notebook puis *Run → Run All Cells*.
Exécuter un notebook ré-entraîne son modèle et met à jour `api/models/`. Pour l'envoyer au site, lancez `python tools/export_models.py`.

## Dépannage

| Problème | Solution |
|----------|----------|
| `'python' n'est pas reconnu` | Python n'est pas dans le PATH : réinstallez-le en cochant *Add python.exe to PATH*. |
| L'installation échoue sur TensorFlow | Utilisez Python 3.10 à 3.13 (64 bits). Vérifiez avec `python --version`. |
| Port 8000 déjà utilisé | Fermez l'autre application, ou lancez `python tools/serve.py 8001`. |
| Le mode avancé ne démarre pas Python | Il télécharge Python une fois depuis un serveur public (jsdelivr.net). Vérifiez que votre réseau l'autorise, puis cliquez sur *Réessayer*. |
| Windows SmartScreen bloque `scripts\run.bat` | Cliquez sur *Informations complémentaires* → *Exécuter quand même*. |

## Déployer votre propre copie gratuitement (facultatif)

Sur https://vercel.com, importez le dépôt GitHub, *Root Directory* = `web`, framework = *Other*. C'est tout : il n'y a pas de serveur.
