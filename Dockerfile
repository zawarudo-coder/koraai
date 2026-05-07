# Stage 1 : Build Frontend (React/Next)
FROM node:20-slim AS frontend
WORKDIR /ui
# Optimisation : on ne copie que les package.json pour mettre en cache les dépendances
COPY kora-ui/package*.json ./
RUN npm ci
COPY kora-ui/ .
RUN npm run build

# Stage 2 : Python Backend (CUDA 12.1 pour ta RTX 5060)
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04
WORKDIR /app

# Installation de Python et des outils système
RUN apt-get update && apt-get install -y python3-pip python3-dev && rm -rf /var/lib/apt/lists/*

# Installation des dépendances Python (SANS || echo pour voir les erreurs réelles)
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# Copie du build frontend depuis le Stage 1
COPY --from=frontend /ui/dist /app/kora-ui/dist

# Copie du reste du code source
COPY . .

CMD ["python3", "main.py"]
