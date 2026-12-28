import asyncio
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

import aio_pika
import numpy as np
import py_eureka_client.eureka_client as eureka_client
from fastapi import FastAPI, HTTPException, Query
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel
from sklearn.linear_model import LinearRegression

# --- CONFIGURATION ---
MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "mediconnect_ms7")
RABBITMQ_URL = os.getenv("RABBITMQ_URL", "amqp://admin:admin@localhost:5672/")
EUREKA_SERVER = os.getenv("EUREKA_SERVER", "http://localhost:8761/eureka/")
SERVICE_PORT = int(os.getenv("SERVICE_PORT", "8087"))

QUEUES_A_ECOUTER = [
    "ReservationCreee",
    "StockFaible",
    "ResultatDisponible",
    "rendezVousReserve.ms7",
    "rendezVousAnnule.ms7",
    "PriseOubliee",
    "AdmissionCreee",
    "SortieEnregistree",
]

# --- MODÈLES / DIAGRAMME DE CLASSES ---
class TypeEvenement(str, Enum):
    RESERVATION_CREEE = "RESERVATION_CREEE"
    STOCK_FAIBLE = "STOCK_FAIBLE"
    RESULTAT_DISPONIBLE = "RESULTAT_DISPONIBLE"
    RENDEZ_VOUS_RESERVE = "RENDEZ_VOUS_RESERVE"
    PRISE_OUBLIEE = "PRISE_OUBLIEE"
    ADMISSION_CREEE = "ADMISSION_CREEE"
    SORTIE_ENREGISTREE = "SORTIE_ENREGISTREE"

class TypePrevision(str, Enum):
    MEDICAMENT = "MEDICAMENT"
    CHAMBRE = "CHAMBRE"

class EvenementRecu(BaseModel):
    id: Optional[str] = None
    type: str
    source: str
    payload: Dict[str, Any]
    recuLe: datetime

class Prevision(BaseModel):
    id: Optional[str] = None
    type: TypePrevision
    cibleId: str
    date: str
    valeurPrevue: float
    risqueRupture: bool

class Recommandation(BaseModel):
    id: Optional[str] = None
    cibleId: str
    action: str
    quantite: int
    creeLe: datetime

# --- BASE DE DONNÉES MONGODB ---
mongo_client = AsyncIOMotorClient(MONGO_URL)
db = mongo_client[MONGO_DB]

# --- PEUPLEMENT INITIAL + ENTRAÎNEMENT ML (7 JOURS) ---
async def initialiser_donnees_et_modele():
    if await db.evenements.count_documents({}) == 0:
        maintenant = datetime.now(timezone.utc)
        historique = []
        for jour in range(1, 8):
            dt = maintenant - timedelta(days=8 - jour)
            historique.append({
                "type": TypeEvenement.RESERVATION_CREEE.value,
                "source": "MS1",
                "payload": {"medicamentId": "MED-PARACETAMOL", "quantite": 10 + jour * 3},
                "recuLe": dt,
            })
            historique.append({
                "type": TypeEvenement.ADMISSION_CREEE.value,
                "source": "MS6",
                "payload": {"service": "CARDIOLOGIE", "chambresOccupees": 14 + jour},
                "recuLe": dt,
            })
        await db.evenements.insert_many(historique)

    await recalculer_previsions_et_recommandations()

async def recalculer_previsions_et_recommandations():
    """Entraîne une régression linéaire sur les événements MongoDB pour prédire les 7 prochains jours."""
    await db.previsions.delete_many({})
    await db.recommandations.delete_many({})

    maintenant = datetime.now(timezone.utc)

    # 1. Prévision médicaments (ex: MED-PARACETAMOL)
    events_med = await db.evenements.find({"payload.medicamentId": {"$exists": True}}).to_list(500)
    by_med: Dict[str, List[float]] = {}
    for ev in events_med:
        med_id = ev["payload"].get("medicamentId", "MED-PARACETAMOL")
        qte = float(ev["payload"].get("quantite", 15))
        by_med.setdefault(med_id, []).append(qte)

    if not by_med:
        by_med["MED-PARACETAMOL"] = [12, 15, 18, 22, 25, 29, 32]

    for med_id, valeurs in by_med.items():
        X = np.arange(len(valeurs)).reshape(-1, 1)
        y = np.array(valeurs)
        model = LinearRegression().fit(X, y)

        for j in range(1, 8):
            pred = max(1.0, round(float(model.predict([[len(valeurs) - 1 + j]])[0]), 2))
            risque = pred > 30.0
            date_cible = (maintenant + timedelta(days=j)).strftime("%Y-%m-%d")
            await db.previsions.insert_one({
                "type": TypePrevision.MEDICAMENT.value,
                "cibleId": med_id,
                "date": date_cible,
                "valeurPrevue": pred,
                "risqueRupture": risque,
            })
            if risque and j == 1:
                await db.recommandations.insert_one({
                    "cibleId": med_id,
                    "action": "REAPPROVISIONNEMENT_URGENT",
                    "quantite": int(pred * 2),
                    "creeLe": maintenant,
                })
                await db.recommandations.insert_one({
                    "cibleId": med_id,
                    "action": "PHARMACIE_PROCHE: Pharmacie Centrale Tunis (1.2 km)",
                    "quantite": int(pred),
                    "creeLe": maintenant,
                })

    # 2. Prévision occupation chambres (7 prochains jours)
    events_ch = await db.evenements.find({"payload.chambresOccupees": {"$exists": True}}).to_list(500)
    valeurs_ch = [float(e["payload"].get("chambresOccupees", 18)) for e in events_ch] or [15, 16, 17, 18, 19, 20, 21]
    X_ch = np.arange(len(valeurs_ch)).reshape(-1, 1)
    model_ch = LinearRegression().fit(X_ch, np.array(valeurs_ch))

    for j in range(1, 8):
        pred_ch = max(1.0, round(float(model_ch.predict([[len(valeurs_ch) - 1 + j]])[0]), 2))
        date_cible = (maintenant + timedelta(days=j)).strftime("%Y-%m-%d")
        await db.previsions.insert_one({
            "type": TypePrevision.CHAMBRE.value,
            "cibleId": "HOPITAL-GENERAL",
            "date": date_cible,
            "valeurPrevue": pred_ch,
            "risqueRupture": pred_ch > 24.0,
        })

# --- CONSOMMATEUR RABBITMQ (ASYNCHRONE) ---
async def ecouter_rabbitmq():
    while True:
        try:
            connection = await aio_pika.connect_robust(RABBITMQ_URL)
            channel = await connection.channel()
            for q_name in QUEUES_A_ECOUTER:
                queue = await channel.declare_queue(q_name, durable=True)

                async def on_message(message: aio_pika.IncomingMessage, source_queue=q_name):
                    async with message.process():
                        body = message.body.decode("utf-8")
                        try:
                            data = json.loads(body)
                        except Exception:
                            data = {"raw": body}
                        await db.evenements.insert_one({
                            "type": source_queue,
                            "source": source_queue.split(".")[-1].upper() if "." in source_queue else "RABBITMQ",
                            "payload": data,
                            "recuLe": datetime.now(timezone.utc),
                        })
                        await recalculer_previsions_et_recommandations()

                await queue.consume(on_message)
            print("[MS7] Connecté à RabbitMQ et écoute des queues durables.")
            await asyncio.Future()
        except Exception as e:
            print(f"[MS7] RabbitMQ indisponible ({e}), nouvelle tentative dans 5s...")
            await asyncio.sleep(5)

# --- CYCLE DE VIE FASTAPI + EUREKA ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    await initialiser_donnees_et_modele()
    rabbit_task = asyncio.create_task(ecouter_rabbitmq())
    try:
        await eureka_client.init_async(
            eureka_server=EUREKA_SERVER,
            app_name="ms7-prediction",
            instance_port=SERVICE_PORT,
            instance_host="localhost",
        )
    except Exception as e:
        print(f"[MS7] Eureka non joignable au démarrage ({e})")
    yield
    rabbit_task.cancel()

app = FastAPI(
    title="MS7 — Prédiction et recommandation",
    description="Prévision de la demande de médicaments, occupation des chambres et recommandations (FastAPI + MongoDB + RabbitMQ)",
    version="1.0.0",
    lifespan=lifespan,
)

def serialize(doc: Dict[str, Any]) -> Dict[str, Any]:
    doc["id"] = str(doc.pop("_id"))
    return doc

# --- LES 4 ENDPOINTS REST DU DIAGRAMME ---
@app.get("/actuator/health")
async def health():
    return {"status": "UP"}

@app.get("/api/forecast/medications", response_model=List[Prevision])
async def get_forecast_medications():
    docs = await db.previsions.find({"type": TypePrevision.MEDICAMENT.value}).to_list(100)
    if not docs:
        raise HTTPException(status_code=404, detail="Aucune prévision de médicament disponible")
    return [serialize(d) for d in docs]

@app.get("/api/forecast/rooms", response_model=List[Prevision])
async def get_forecast_rooms(jours: int = Query(default=7, ge=1, le=30)):
    docs = await db.previsions.find({"type": TypePrevision.CHAMBRE.value}).limit(jours).to_list(jours)
    return [serialize(d) for d in docs]

@app.get("/api/recommendations/pharmacies", response_model=List[Recommandation])
async def get_recommendations_pharmacies():
    docs = await db.recommandations.find({"action": {"$regex": "^PHARMACIE_PROCHE"}}).to_list(50)
    if not docs:
        raise HTTPException(status_code=404, detail="Aucune recommandation de pharmacie")
    return [serialize(d) for d in docs]

@app.get("/api/recommendations/restock", response_model=List[Recommandation])
async def get_recommendations_restock():
    docs = await db.recommandations.find({"action": "REAPPROVISIONNEMENT_URGENT"}).to_list(50)
    if not docs:
        raise HTTPException(status_code=404, detail="Aucune recommandation de réapprovisionnement")
    return [serialize(d) for d in docs]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=SERVICE_PORT, reload=True)
