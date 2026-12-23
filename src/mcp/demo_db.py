"""Base de démonstration SQLite fictive pour le serveur MCP automobile.

10 véhicules, ~40 interventions cohérentes avec les axes du corpus
(éclairage, capteurs, climatisation, échappement, électricité, freinage,
refroidissement) et quelques ordres de réparation ouverts.

Toutes les données sont fictives (marque/modèle/anecdotes inventés).
Le seed est déterministe : `python scripts/seed_mcp_db.py --reset` recrée
la base à l'identique. Le serveur l'initialise automatiquement si vide.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id TEXT PRIMARY KEY,
    brand TEXT NOT NULL,
    model TEXT NOT NULL,
    year INTEGER NOT NULL,
    plate TEXT,
    fictive INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS interventions (
    event_id TEXT PRIMARY KEY,
    vehicle_id TEXT NOT NULL REFERENCES vehicles(vehicle_id),
    occurred_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    axis TEXT NOT NULL,
    summary TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'info',
    doc_ref TEXT,
    fictive INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS repair_orders (
    order_id TEXT PRIMARY KEY,
    vehicle_id TEXT NOT NULL REFERENCES vehicles(vehicle_id),
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'medium',
    created_at TEXT NOT NULL,
    approved_by TEXT,
    idempotency_key TEXT UNIQUE,
    fictive INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_interventions_vehicle ON interventions(vehicle_id);
CREATE INDEX IF NOT EXISTS idx_orders_vehicle ON repair_orders(vehicle_id);
"""

# ---------------------------------------------------------------- seed data
VEHICLES = [
    ("VEH-2000", "Ford", "Transit 2.0 TDCi", 2020, "AB-123-CD"),
    ("VEH-2001", "Renault", "Clio V 1.5 dCi", 2019, "EF-456-GH"),
    ("VEH-2002", "Peugeot", "308 1.6 BlueHDi", 2021, "IJ-789-KL"),
    ("VEH-2003", "Volkswagen", "Golf 8 2.0 TDI", 2022, "MN-012-OP"),
    ("VEH-2004", "Toyota", "Corolla 1.8 Hybrid", 2021, "QR-345-ST"),
    ("VEH-2005", "Ford", "Focus 1.5 TDCi", 2018, "UV-678-WX"),
    ("VEH-2006", "Renault", "Megane 1.5 Blue dCi", 2020, "YZ-901-AB"),
    ("VEH-2007", "Peugeot", "3008 2.0 BlueHDi", 2023, "CD-234-EF"),
    ("VEH-2008", "Volkswagen", "Polo 1.0 TSI", 2020, "GH-567-IJ"),
    ("VEH-2009", "Toyota", "Yaris 1.5 Hybrid", 2022, "KL-890-MN"),
]

# (event_id, vehicle_id, date, kind, axis, summary, severity, doc_ref)
INTERVENTIONS = [
    # VEH-2000 — diesel : capteurs + échappement + éclairage
    ("EVT-0001", "VEH-2000", "2026-09-14", "maintenance", "capteurs", "Vidange moteur et remplacement du filtre à huile.", "info", "AUTO-REF-001:p2"),
    ("EVT-0002", "VEH-2000", "2026-10-02", "diagnostic", "capteurs", "Défaut DTC P0420 (rendement catalyseur) ; remplacement sonde lambda amont programmé.", "warning", "AUTO-CAP-002:p9"),
    ("EVT-0003", "VEH-2000", "2026-10-20", "repair", "echappement", "Remplacement du catalyseur et contrôle du circuit AdBlue/SCR.", "warning", "AUTO-ECH-002:p3"),
    ("EVT-0004", "VEH-2000", "2026-11-05", "maintenance", "eclairage", "Remplacement ampoule de projecteur droit et réglage faisceau.", "info", "AUTO-ECL-003:p1"),
    # VEH-2001 — diesel : climatisation + capteurs
    ("EVT-0005", "VEH-2001", "2026-09-22", "diagnostic", "climatisation", "Climatisation peu efficace ; contrôle pression circuit et compresseur.", "warning", "AUTO-CLM-002:p11"),
    ("EVT-0006", "VEH-2001", "2026-10-08", "repair", "climatisation", "Recharge frigorigène R-1234yf par station agréée, contrôle étanchéité.", "info", "AUTO-CLM-001:p4"),
    ("EVT-0007", "VEH-2001", "2026-10-25", "diagnostic", "capteurs", "ABS : voyant allumé, contrôle capteurs vitesse de roue HELLA.", "warning", "AUTO-CAP-001:p6"),
    # VEH-2002 — diesel : échappement + éclairage LED
    ("EVT-0008", "VEH-2002", "2026-09-30", "maintenance", "echappement", "Remplacement filtre à particules (FAP) etadditifs Eolys.", "warning", "AUTO-ECH-001:p13"),
    ("EVT-0009", "VEH-2002", "2026-10-12", "repair", "eclairage", "Réglage projecteurs LED après remplacement pare-brise.", "info", "AUTO-ECL-005:p2"),
    # VEH-2003 — diesel : électricité + capteurs
    ("EVT-0010", "VEH-2003", "2026-10-01", "diagnostic", "electricite", "Court-circuit faisceau moteur ; repérage connectiques sur schéma HDI.", "critical", "AUTO-SCH-HDI-001:p1"),
    ("EVT-0011", "VEH-2003", "2026-10-15", "repair", "electricite", "Remplacement faisceau moteur (réf. 5DV 907 429 B) et contrôle fusibles.", "critical", "AUTO-SCH-HDI-001:p1-tile-3x2"),
    ("EVT-0012", "VEH-2003", "2026-11-02", "diagnostic", "capteurs", "Sonde lambda aval : tension de référence hors plage au multimètre.", "warning", "AUTO-CAP-002:p15"),
    # VEH-2004 — hybride : refroidissement + éclairage
    ("EVT-0013", "VEH-2004", "2026-09-18", "maintenance", "refroidissement", "Vidange circuit de refroidissement et purge.", "info", "AUTO-REF-002:p3"),
    ("EVT-0014", "VEH-2004", "2026-10-05", "diagnostic", "refroidissement", "Température moteur haute ; thermistance et thermostat vérifiés.", "warning", "AUTO-REF-003:p7"),
    ("EVT-0015", "VEH-2004", "2026-10-28", "maintenance", "eclairage", "Contrôle projecteurs LED et calculateur d'éclairage.", "info", "AUTO-ECL-004:p1"),
    # VEH-2005 — diesel ancien : éclairage xénon + freinage
    ("EVT-0016", "VEH-2005", "2026-09-25", "repair", "eclairage", "Remplacement ballast xénon (HID) après contrôle haute tension.", "warning", "AUTO-ECL-001:p7"),
    ("EVT-0017", "VEH-2005", "2026-10-10", "maintenance", "freinage", "Remplacement plaquettes et disques de frein avant (HELLa).", "info", "AUTO-FRN-001:p2"),
    ("EVT-0018", "VEH-2005", "2026-10-30", "diagnostic", "capteurs", "Défaut DTC P0135 : circuit sonde lambda amont ouvert.", "warning", "AUTO-CAP-002:p9"),
    # VEH-2006 — diesel : climatisation + échappement
    ("EVT-0019", "VEH-2006", "2026-10-03", "diagnostic", "climatisation", "Compresseur bruyant et capacité de refroidissement insuffisante.", "warning", "AUTO-CLM-002:p11"),
    ("EVT-0020", "VEH-2006", "2026-10-19", "repair", "climatisation", "Remplacement compresseur de climatisation et adsorption.", "warning", "AUTO-CLM-002:p11"),
    ("EVT-0021", "VEH-2006", "2026-11-01", "diagnostic", "echappement", "Régénération FAP forcée ; contrôle capteur différentiel pression.", "info", "AUTO-ECH-001:p3"),
    # VEH-2007 — diesel récent : capteurs + échappement
    ("EVT-0022", "VEH-2007", "2026-09-27", "maintenance", "capteurs", "Remplacement filtre à air et filtres habitacle.", "info", "AUTO-REF-001:p1"),
    ("EVT-0023", "VEH-2007", "2026-10-14", "diagnostic", "echappement", "Post-traitement : alerte SCR/AdBlue, contrôle qualité du liquide.", "warning", "AUTO-ECH-002:p13"),
    ("EVT-0024", "VEH-2007", "2026-10-29", "repair", "echappement", "Purge et amorçage pompe AdBlue, reset compteur qualité.", "info", "AUTO-ECH-002:p13"),
    # VEH-2008 — essence : éclairage + électricité
    ("EVT-0025", "VEH-2008", "2026-09-20", "repair", "eclairage", "Projecteur gauche grillé : remplacement LED complet et codage.", "info", "AUTO-ECL-005:p2"),
    ("EVT-0026", "VEH-2008", "2026-10-07", "diagnostic", "electricite", "Voyant batterie : charge alternateur mesurée à 13,9 V.", "warning", "AUTO-SCH-HDI-001:p1"),
    ("EVT-0027", "VEH-2008", "2026-10-24", "maintenance", "climatisation", "Recharge climatisation R-134a et contrôle compresseur.", "info", "AUTO-CLM-001:p4"),
    # VEH-2009 — hybride : refroidissement + capteurs
    ("EVT-0028", "VEH-2009", "2026-09-16", "maintenance", "refroidissement", "Contrôle niveau liquide de refroidissement hybride.", "info", "AUTO-REF-003:p7"),
    ("EVT-0029", "VEH-2009", "2026-10-04", "diagnostic", "capteurs", "ABS intermittent ; contrôle capteur vitesse de roue avant droit.", "warning", "AUTO-CAP-001:p6"),
    ("EVT-0030", "VEH-2009", "2026-10-21", "repair", "capteurs", "Remplacement capteur ABS et purge calculateur.", "info", "AUTO-CAP-001:p6"),
    # Interventions transverses (atelier mutualisé)
    ("EVT-0031", "VEH-2001", "2026-11-03", "maintenance", "freinage", "Contrôle plaquettes de frein arrière et purge circuit.", "info", "AUTO-FRN-001:p2"),
    ("EVT-0032", "VEH-2004", "2026-11-04", "maintenance", "eclairage", "Remplacement ampoules de feux de détresse.", "info", "AUTO-ECL-003:p1"),
    ("EVT-0033", "VEH-2006", "2026-11-05", "diagnostic", "capteurs", "Sonar de recul HS : contrôle capteurs stationnement.", "info", "AUTO-CAP-001:p9"),
    ("EVT-0034", "VEH-2008", "2026-11-06", "maintenance", "refroidissement", "Rinçage et purge circuit de refroidissement (instructions HELLA).", "info", "AUTO-REF-002:p3"),
    ("EVT-0035", "VEH-2002", "2026-11-07", "maintenance", "climatisation", "Contrôle filtres habitacle et désinfection evaporateur.", "info", "AUTO-CLM-001:p1"),
    ("EVT-0036", "VEH-2003", "2026-11-08", "diagnostic", "echappement", "Régénération FAP périodique ; relevés différentiels de pression.", "info", "AUTO-ECH-001:p3"),
    ("EVT-0037", "VEH-2005", "2026-11-09", "maintenance", "electricite", "Contrôle batteries et serrage cosses (faisceau moteur).", "info", "AUTO-SCH-HDI-001:p1"),
    ("EVT-0038", "VEH-2007", "2026-11-10", "diagnostic", "capteurs", "DTC P0420 récurrent : analyse tendance sonde lambda.", "warning", "AUTO-CAP-002:p15"),
    ("EVT-0039", "VEH-2009", "2026-11-11", "maintenance", "eclairage", "Réglage projecteurs après remplacement pare-chocs.", "info", "AUTO-ECL-004:p1"),
    ("EVT-0040", "VEH-2000", "2026-11-12", "diagnostic", "freinage", "Voyant ABS après EVT-0007 : contrôle capteurs de roue.", "warning", "AUTO-CAP-001:p6"),
]

# (order_id, vehicle_id, title, description, status, priority, created_at, approved_by, idempotency_key)
ORDERS = [
    ("TKT-1001", "VEH-2000", "Remplacement sonde lambda amont + catalyste", "DTC P0420 récurrent (EVT-0002/EVT-0003) : remplacer sonde amont, vérifier catalyseur et circuit AdBlue.", "open", "high", "2026-10-21T09:00:00+00:00", "admin", "seed-tkt-1001"),
    ("TKT-1002", "VEH-2005", "Ballast xénonprojecteur droit", "Ballast HID défectueux (EVT-0016) : remplacement après coupure haute tension, réamorçage et réglage faisceau.", "open", "medium", "2026-09-26T14:30:00+00:00", "admin", "seed-tkt-1002"),
    ("TKT-1003", "VEH-2003", "Faisceau moteur — court-circuit", "Court-circuit localisé (EVT-0010) : remplacement faisceau 5DV 907 429 B et contrôle fusibles intégrés.", "in_progress", "critical", "2026-10-02T08:15:00+00:00", "admin", "seed-tkt-1003"),
    ("TKT-1004", "VEH-2006", "Compresseur climatisation", "Compresseur bruyant + recharge effectuée (EVT-0019/0020) : remplacer compresseur et adsorption.", "open", "high", "2026-10-20T11:00:00+00:00", "admin", "seed-tkt-1004"),
    ("TKT-1005", "VEH-2001", "Capteurs ABS — voyant allumé", "Voyant ABS après contrôle capteurs (EVT-0007) : remplacer capteur vitesse roue avant gauche.", "open", "medium", "2026-10-26T16:45:00+00:00", "admin", "seed-tkt-1005"),
    ("TKT-1006", "VEH-2007", "Qualité AdBlue / SCR", "Alerte qualité liquide AdBlue (EVT-0023) : purge, amorçage pompe, reset compteur.", "in_progress", "medium", "2026-10-30T10:00:00+00:00", "admin", "seed-tkt-1006"),
]

OPEN_STATUSES = {"open", "in_progress", "pending_approval", "approved", "created_simulated"}


def default_db_path() -> Path:
    env = os.getenv("MAINTIDOC_MCP_DB_PATH", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "storage" / "mcp" / "maintidoc_demo.db"


class DemoDB:
    """Accès SQLite à la base véhicules fictive (thread-safe via connexions courtes)."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            self._seed_if_empty(conn)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------- seed ---
    def _seed_if_empty(self, conn: sqlite3.Connection) -> None:
        count = conn.execute("SELECT COUNT(*) AS n FROM vehicles").fetchone()["n"]
        if count:
            return
        conn.executemany(
            "INSERT INTO vehicles (vehicle_id, brand, model, year, plate, fictive) VALUES (?,?,?,?,?,1)",
            VEHICLES,
        )
        conn.executemany(
            "INSERT INTO interventions (event_id, vehicle_id, occurred_at, kind, axis, summary, severity, doc_ref, fictive)"
            " VALUES (?,?,?,?,?,?,?,?,1)",
            INTERVENTIONS,
        )
        conn.executemany(
            "INSERT INTO repair_orders (order_id, vehicle_id, title, description, status, priority, created_at, approved_by, idempotency_key, fictive)"
            " VALUES (?,?,?,?,?,?,?,?,?,1)",
            ORDERS,
        )

    # ------------------------------------------------------------ lectures
    def list_vehicles(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM vehicles ORDER BY vehicle_id").fetchall()
        return [dict(r) for r in rows]

    def get_vehicle(self, vehicle_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM vehicles WHERE vehicle_id = ?", (vehicle_id,)).fetchone()
        return dict(row) if row else None

    def get_history(self, vehicle_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM interventions WHERE vehicle_id = ? ORDER BY occurred_at DESC, event_id",
                (vehicle_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_open_orders(self, vehicle_id: str | None = None) -> list[dict]:
        sql = "SELECT * FROM repair_orders WHERE status IN (%s)" % ",".join("?" * len(OPEN_STATUSES))
        params: list = sorted(OPEN_STATUSES)
        if vehicle_id:
            sql += " AND vehicle_id = ?"
            params.append(vehicle_id)
        sql += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def find_order_by_idempotency(self, key: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM repair_orders WHERE idempotency_key = ?", (key,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------ écriture
    def create_order(self, vehicle_id: str, title: str, description: str,
                     idempotency_key: str, approved_by: str = "",
                     priority: str = "medium") -> dict:
        """Crée un ordre de réparation ; dédoublonne par clé d'idempotence."""
        existing = self.find_order_by_idempotency(idempotency_key)
        if existing:
            return {**existing, "deduplicated": True}
        if priority not in {"low", "medium", "high", "critical"}:
            priority = "medium"
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM repair_orders").fetchone()
            seq = int(row["n"]) + 1001
            order_id = f"TKT-{seq}"
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO repair_orders (order_id, vehicle_id, title, description, status, priority,"
                " created_at, approved_by, idempotency_key, fictive) VALUES (?,?,?,?,?,?,?,?,?,1)",
                (order_id, vehicle_id, title, description, "open", priority, now, approved_by or None, idempotency_key),
            )
        created = self.get_order(order_id)
        return {**created, "deduplicated": False}

    def get_order(self, order_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM repair_orders WHERE order_id = ?", (order_id,)).fetchone()
        return dict(row) if row else None


def reset_db(db_path: str | Path | None = None) -> Path:
    """Supprime et recrée la base (usage : scripts/seed_mcp_db.py --reset)."""
    path = Path(db_path) if db_path else default_db_path()
    if path.exists():
        path.unlink()
    DemoDB(path)
    return path
