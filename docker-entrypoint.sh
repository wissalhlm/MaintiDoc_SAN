#!/bin/sh
set -e

# Provisionne les utilisateurs bcrypt au premier démarrage (volume storage persistant).
python scripts/init_auth.py

exec streamlit run streamlit_app.py --server.address=0.0.0.0 --server.port=8501
