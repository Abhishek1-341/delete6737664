import os
from sqlalchemy import create_engine, Column, Integer, Float, String, Date, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'hyperopt.db')
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
DATABASE_URL = f'sqlite:///{DB_PATH}'

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class MandiSpotLedger(Base):
    __tablename__ = 'mandi_spot_ledger'
    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(String(10), index=True)
    commodity = Column(String(50), index=True)
    mandi = Column(String(50), index=True)
    state = Column(String(50))
    modal_price = Column(Float)
    min_price = Column(Float)
    max_price = Column(Float)
    arrivals_mt = Column(Float)

class ContractFarmingLedger(Base):
    __tablename__ = 'contract_farming_ledger'
    id = Column(Integer, primary_key=True, autoincrement=True)
    contract_id = Column(String(50), index=True)
    farmer_id = Column(String(50), index=True)
    farmer_name = Column(String(100))
    cluster_region = Column(String(50))
    commodity = Column(String(50), index=True)
    contract_floor_price = Column(Float)
    committed_volume_mt = Column(Float)
    delivered_volume_mt = Column(Float)
    grade_a_ratio = Column(Float)
    grade_b_ratio = Column(Float)
    grade_c_ratio = Column(Float)
    brix_level = Column(Float)
    moisture_pct = Column(Float)
    side_selling_default_prob = Column(Float)
    batch_date = Column(String(10))

class ColdChainTelemetry(Base):
    __tablename__ = 'cold_chain_telemetry'
    id = Column(Integer, primary_key=True, autoincrement=True)
    telemetry_id = Column(String(50), index=True)
    timestamp = Column(String(25), index=True)
    date = Column(String(10), index=True)
    reefer_id = Column(String(50), index=True)
    commodity = Column(String(50), index=True)
    origin_mandi = Column(String(50))
    destination_hub = Column(String(50))
    transit_hours = Column(Float)
    cabin_temp_c = Column(Float)
    rh_pct = Column(Float)
    vibration_index = Column(Float)
    fuel_cost_per_km = Column(Float)
    distance_km = Column(Float)
    total_transit_cost = Column(Float)
    spoilage_loss_pct = Column(Float)
    sensor_health_status = Column(String(50))

class MacroWeatherLedger(Base):
    __tablename__ = 'macro_weather_ledger'
    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(String(10), index=True)
    region = Column(String(50), index=True)
    t_max_c = Column(Float)
    t_min_c = Column(Float)
    rainfall_anomaly_mm = Column(Float)
    heatwave_index = Column(Float)
    relative_humidity_pct = Column(Float)

class ExportMaritimeLedger(Base):
    __tablename__ = 'export_maritime_ledger'
    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(String(10), index=True)
    commodity = Column(String(50), index=True)
    origin_port = Column(String(50))
    destination_hub = Column(String(50), index=True)
    fob_port_price = Column(Float)
    cif_price = Column(Float)
    ocean_freight_inr = Column(Float)
    mep_tariff_usd = Column(Float)
    export_margin_inr_mt = Column(Float)
    customs_clearance_days = Column(Float)
    data_freshness_score = Column(Float)

class ContextualNewsFeed(Base):
    __tablename__ = 'contextual_news_feed'
    id = Column(Integer, primary_key=True, autoincrement=True)
    bulletin_id = Column(String(50), index=True)
    date = Column(String(10), index=True)
    headline = Column(String(255))
    content = Column(Text)
    corridor_affected = Column(String(100))
    commodity_affected = Column(String(50))
    impact_type = Column(String(50))
    sentiment_score = Column(Float)

class AnalystFeedbackLedger(Base):
    __tablename__ = 'analyst_feedback_ledger'
    id = Column(Integer, primary_key=True, autoincrement=True)
    feedback_id = Column(String(50), index=True)
    timestamp = Column(String(25))
    scenario_id = Column(String(100))
    user_persona = Column(String(50))
    recommendation_id = Column(String(100))
    action_taken = Column(String(50))
    user_notes = Column(Text)
    adjusted_parameters = Column(Text)

def init_db():
    Base.metadata.create_all(bind=engine)
    print(f'Database initialized at {DB_PATH}')

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def query_df(query_str: str, params: dict = None) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql_query(query_str, conn, params=params)
