"""Simulateur et IA pour 7 Wonders (deuxième édition, 3 joueurs)."""
import hashlib
from pathlib import Path

import numba

# numba ne recompile une fonction que si SON fichier change. Or modifier une carte dans
# donnees.py change le comportement de tout le reste : on lie donc le cache à tous les fichiers.
_ici = Path(__file__).parent
_h = hashlib.sha1(b"".join(f.read_bytes() for f in sorted(_ici.glob("*.py")))).hexdigest()[:12]
numba.config.CACHE_DIR = str(_ici / "__pycache__" / f"numba-{_h}")
