import sys
import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.database import (
    init_db, engine, SessionLocal,
    MandiSpotLedger, ContractFarmingLedger, ColdChainTelemetry,
    MacroWeatherLedger, ExportMaritimeLedger, ContextualNewsFeed
)

np.random.seed(42)
random.seed(42)

COMMODITIES = {
    'Tomato': {'base_price': 1800, 'volatility': 0.18, 'shelf_days': 7, 'brix': 4.8, 'moisture': 94.0, 'k0': 0.008, 'Ea': 48000, 'opt_temp': 12.0},
    'Onion': {'base_price': 2200, 'volatility': 0.12, 'shelf_days': 45, 'brix': 11.5, 'moisture': 86.0, 'k0': 0.0012, 'Ea': 38000, 'opt_temp': 2.0},
    'Potato': {'base_price': 1400, 'volatility': 0.08, 'shelf_days': 60, 'brix': 6.0, 'moisture': 78.0, 'k0': 0.0009, 'Ea': 35000, 'opt_temp': 4.0},
    'Green Chilli': {'base_price': 3800, 'volatility': 0.22, 'shelf_days': 10, 'brix': 7.2, 'moisture': 88.0, 'k0': 0.006, 'Ea': 45000, 'opt_temp': 8.0},
    'Garlic': {'base_price': 9500, 'volatility': 0.15, 'shelf_days': 90, 'brix': 18.0, 'moisture': 65.0, 'k0': 0.0006, 'Ea': 32000, 'opt_temp': 1.0},
    'Ginger': {'base_price': 8200, 'volatility': 0.14, 'shelf_days': 50, 'brix': 9.5, 'moisture': 82.0, 'k0': 0.0015, 'Ea': 39000, 'opt_temp': 12.0}
}

MANDIS = [
    {'name': 'Nashik', 'state': 'Maharashtra', 'type': 'origin', 'lat': 19.9975, 'lon': 73.7898},
    {'name': 'Lasalgaon', 'state': 'Maharashtra', 'type': 'origin', 'lat': 20.1462, 'lon': 74.2285},
    {'name': 'Pimpalgaon', 'state': 'Maharashtra', 'type': 'origin', 'lat': 20.1718, 'lon': 73.9856},
    {'name': 'Kolar', 'state': 'Karnataka', 'type': 'origin', 'lat': 13.1367, 'lon': 78.1291},
    {'name': 'Azadpur Delhi', 'state': 'Delhi NCR', 'type': 'destination_metro', 'lat': 28.7041, 'lon': 77.1025},
    {'name': 'Vashi Mumbai', 'state': 'Maharashtra', 'type': 'destination_metro', 'lat': 19.0760, 'lon': 72.8777},
    {'name': 'Bangalore', 'state': 'Karnataka', 'type': 'destination_metro', 'lat': 12.9716, 'lon': 77.5946},
    {'name': 'Chennai', 'state': 'Tamil Nadu', 'type': 'destination_metro', 'lat': 13.0827, 'lon': 80.2707},
    {'name': 'Kolkata', 'state': 'West Bengal', 'type': 'destination_metro', 'lat': 22.5726, 'lon': 88.3639}
]

CORRIDORS = [
    {'origin': 'Nashik', 'dest': 'Azadpur Delhi', 'dist_km': 1350, 'base_hours': 28, 'fuel_per_km': 28.0},
    {'origin': 'Nashik', 'dest': 'Vashi Mumbai', 'dist_km': 170, 'base_hours': 5, 'fuel_per_km': 26.0},
    {'origin': 'Lasalgaon', 'dest': 'Azadpur Delhi', 'dist_km': 1320, 'base_hours': 27, 'fuel_per_km': 28.0},
    {'origin': 'Lasalgaon', 'dest': 'Vashi Mumbai', 'dist_km': 210, 'base_hours': 6, 'fuel_per_km': 26.0},
    {'origin': 'Pimpalgaon', 'dest': 'Azadpur Delhi', 'dist_km': 1340, 'base_hours': 28, 'fuel_per_km': 28.0},
    {'origin': 'Kolar', 'dest': 'Bangalore', 'dist_km': 70, 'base_hours': 2.5, 'fuel_per_km': 24.0},
    {'origin': 'Kolar', 'dest': 'Chennai', 'dist_km': 280, 'base_hours': 7, 'fuel_per_km': 26.0},
    {'origin': 'Nashik', 'dest': 'Kolkata', 'dist_km': 1650, 'base_hours': 36, 'fuel_per_km': 30.0}
]

EXPORT_HUBS = [
    {'port': 'Nhava Sheva', 'hub': 'Dubai - Al Aweer', 'freight_inr_mt': 8500, 'cif_multiplier': 1.65, 'lead_days': 4.0},
    {'port': 'Nhava Sheva', 'hub': 'Singapore - Pasir Panjang', 'freight_inr_mt': 14200, 'cif_multiplier': 1.85, 'lead_days': 7.0},
    {'port': 'Chennai Port', 'hub': 'Colombo', 'freight_inr_mt': 5500, 'cif_multiplier': 1.45, 'lead_days': 2.5},
    {'port': 'Mundra', 'hub': 'Dubai - Al Aweer', 'freight_inr_mt': 8200, 'cif_multiplier': 1.60, 'lead_days': 4.0}
]

FARMERS = [
    {'id': 'FAR-001', 'name': 'Kailash Patil', 'cluster': 'Nashik', 'commodity': 'Tomato', 'floor': 1650, 'cap_mt': 120, 'base_brix': 5.2, 'base_moisture': 93.5},
    {'id': 'FAR-002', 'name': 'Sanjay Shinde', 'cluster': 'Nashik', 'commodity': 'Tomato', 'floor': 1620, 'cap_mt': 150, 'base_brix': 4.9, 'base_moisture': 94.0},
    {'id': 'FAR-003', 'name': 'Bapu Dhumal', 'cluster': 'Lasalgaon', 'commodity': 'Onion', 'floor': 1950, 'cap_mt': 300, 'base_brix': 12.0, 'base_moisture': 85.0},
    {'id': 'FAR-004', 'name': 'Devidas Jadhav', 'cluster': 'Lasalgaon', 'commodity': 'Onion', 'floor': 1900, 'cap_mt': 250, 'base_brix': 11.8, 'base_moisture': 86.0},
    {'id': 'FAR-005', 'name': 'Ramesh Gowda', 'cluster': 'Kolar', 'commodity': 'Tomato', 'floor': 1580, 'cap_mt': 180, 'base_brix': 5.1, 'base_moisture': 93.8},
    {'id': 'FAR-006', 'name': 'Muniyappa Reddy', 'cluster': 'Kolar', 'commodity': 'Green Chilli', 'floor': 3400, 'cap_mt': 80, 'base_brix': 7.5, 'base_moisture': 87.0},
    {'id': 'FAR-007', 'name': 'Vasantrao More', 'cluster': 'Pimpalgaon', 'commodity': 'Tomato', 'floor': 1600, 'cap_mt': 140, 'base_brix': 5.0, 'base_moisture': 94.2},
    {'id': 'FAR-008', 'name': 'Ashok Gholap', 'cluster': 'Nashik', 'commodity': 'Garlic', 'floor': 8800, 'cap_mt': 60, 'base_brix': 18.5, 'base_moisture': 64.0},
    {'id': 'FAR-009', 'name': 'Pravin Gaikwad', 'cluster': 'Lasalgaon', 'commodity': 'Potato', 'floor': 1250, 'cap_mt': 400, 'base_brix': 6.2, 'base_moisture': 77.0},
    {'id': 'FAR-010', 'name': 'Subhash Thombare', 'cluster': 'Nashik', 'commodity': 'Ginger', 'floor': 7600, 'cap_mt': 90, 'base_brix': 9.8, 'base_moisture': 81.5}
]

def generate_dataset():
    init_db()
    db = SessionLocal()
    
    db.query(MandiSpotLedger).delete()
    db.query(ContractFarmingLedger).delete()
    db.query(ColdChainTelemetry).delete()
    db.query(MacroWeatherLedger).delete()
    db.query(ExportMaritimeLedger).delete()
    db.query(ContextualNewsFeed).delete()
    db.commit()
    
    start_date = datetime.now().date() - timedelta(days=180)
    print(f'Synthesizing 180 days of multi-source ledger data from {start_date} to {datetime.now().date()}...')
    
    weather_records = []
    regions = ['Maharashtra', 'Karnataka', 'Delhi NCR', 'Tamil Nadu', 'West Bengal']
    for day_idx in range(181):
        cur_date = start_date + timedelta(days=day_idx)
        date_str = cur_date.strftime('%Y-%m-%d')
        seasonal_temp = 28.0 + 8.0 * np.sin(2 * np.pi * (day_idx + 30) / 365.0)
        
        for reg in regions:
            t_max = seasonal_temp + np.random.normal(2.0, 1.5)
            t_min = t_max - np.random.uniform(8.0, 14.0)
            rainfall = max(0.0, np.random.exponential(3.0) - 2.5)
            heatwave_idx = max(0.0, min(100.0, (t_max - 35.0) * 10.0)) if t_max > 35.0 else 0.0
            rh = max(30.0, min(95.0, 65.0 - (t_max - 30.0) * 1.5 + rainfall * 3.0))
            
            if 145 <= day_idx <= 155 and reg in ['Maharashtra', 'Delhi NCR']:
                t_max += np.random.uniform(6.5, 9.0)
                heatwave_idx = np.random.uniform(82.0, 98.0)
                rh = max(25.0, rh - 20.0)
            
            weather_records.append(MacroWeatherLedger(
                date=date_str,
                region=reg,
                t_max_c=round(float(t_max), 2),
                t_min_c=round(float(t_min), 2),
                rainfall_anomaly_mm=round(float(rainfall), 2),
                heatwave_index=round(float(heatwave_idx), 2),
                relative_humidity_pct=round(float(rh), 2)
            ))
    db.bulk_save_objects(weather_records)
    db.commit()
    print(f'Generated {len(weather_records)} weather records.')

    mandi_records = []
    price_tracker = {c: {m['name']: COMMODITIES[c]['base_price'] for m in MANDIS} for c in COMMODITIES}
    
    for day_idx in range(181):
        cur_date = start_date + timedelta(days=day_idx)
        date_str = cur_date.strftime('%Y-%m-%d')
        
        for comm, cdata in COMMODITIES.items():
            base = cdata['base_price']
            vol = cdata['volatility']
            
            for m in MANDIS:
                m_name = m['name']
                prev_p = price_tracker[comm][m_name]
                shock = np.random.normal(0, vol * base * 0.04)
                trend = (base - prev_p) * 0.05
                metro_premium = 450.0 if m['type'] == 'destination_metro' else 0.0
                arrivals = max(10.0, np.random.normal(250.0, 45.0) if m['type'] == 'origin' else np.random.normal(450.0, 60.0))
                new_price = prev_p + shock + trend + (metro_premium * 0.02)
                
                if 145 <= day_idx <= 155 and comm == 'Tomato':
                    if m_name == 'Nashik':
                        arrivals = max(20.0, arrivals * 0.6)
                        new_price = base * 1.35 + np.random.uniform(50, 150)
                    elif m_name == 'Azadpur Delhi':
                        arrivals = max(15.0, arrivals * 0.35)
                        new_price = base * 1.95 + np.random.uniform(100, 300)
                
                if 160 <= day_idx <= 170 and comm == 'Onion':
                    if m_name in ['Lasalgaon', 'Pimpalgaon', 'Nashik']:
                        arrivals = arrivals * 2.8
                        new_price = base * 0.60 - np.random.uniform(50, 120)
                    elif m_name in ['Azadpur Delhi', 'Vashi Mumbai']:
                        new_price = base * 0.75
                
                new_price = max(base * 0.4, min(base * 2.8, new_price))
                price_tracker[comm][m_name] = new_price
                spread_half = new_price * np.random.uniform(0.03, 0.07)
                
                mandi_records.append(MandiSpotLedger(
                    date=date_str,
                    commodity=comm,
                    mandi=m_name,
                    state=m['state'],
                    modal_price=round(float(new_price), 2),
                    min_price=round(float(new_price - spread_half), 2),
                    max_price=round(float(new_price + spread_half), 2),
                    arrivals_mt=round(float(arrivals), 2)
                ))
    db.bulk_save_objects(mandi_records)
    db.commit()
    print(f'Generated {len(mandi_records)} mandi spot records.')

    contract_records = []
    for day_idx in range(0, 181, 7):
        cur_date = start_date + timedelta(days=day_idx)
        date_str = cur_date.strftime('%Y-%m-%d')
        
        for f in FARMERS:
            comm = f['commodity']
            cluster_spot = price_tracker[comm][f['cluster']]
            floor = f['floor']
            
            price_ratio = cluster_spot / floor
            if price_ratio > 1.25:
                default_prob = min(0.65, (price_ratio - 1.25) * 1.5 + 0.15)
            elif price_ratio < 0.85:
                default_prob = 0.02
            else:
                default_prob = 0.05
            
            is_default = np.random.rand() < default_prob
            committed = f['cap_mt'] / 4.0
            delivered = committed * (np.random.uniform(0.3, 0.6) if is_default else np.random.uniform(0.92, 1.05))
            
            brix = max(2.0, np.random.normal(f['base_brix'], 0.4))
            moisture = max(50.0, min(98.0, np.random.normal(f['base_moisture'], 1.2)))
            
            grade_a = max(0.5, min(0.95, 0.82 + (brix - f['base_brix']) * 0.1 - np.random.uniform(0, 0.1)))
            grade_b = max(0.03, (1.0 - grade_a) * 0.7)
            grade_c = max(0.01, 1.0 - grade_a - grade_b)
            
            contract_records.append(ContractFarmingLedger(
                contract_id=f"CNT-{f['id']}-{date_str}",
                farmer_id=f['id'],
                farmer_name=f['name'],
                cluster_region=f['cluster'],
                commodity=comm,
                contract_floor_price=round(float(floor), 2),
                committed_volume_mt=round(float(committed), 2),
                delivered_volume_mt=round(float(delivered), 2),
                grade_a_ratio=round(float(grade_a), 3),
                grade_b_ratio=round(float(grade_b), 3),
                grade_c_ratio=round(float(grade_c), 3),
                brix_level=round(float(brix), 2),
                moisture_pct=round(float(moisture), 2),
                side_selling_default_prob=round(float(default_prob), 3),
                batch_date=date_str
            ))
    db.bulk_save_objects(contract_records)
    db.commit()
    print(f'Generated {len(contract_records)} contract farming records.')

    telemetry_records = []
    reefer_ids = [f'REEFER-IND-{i:03d}' for i in range(1, 21)]
    
    for day_idx in range(181):
        cur_date = start_date + timedelta(days=day_idx)
        date_str = cur_date.strftime('%Y-%m-%d')
        
        for corr in CORRIDORS:
            for comm, cinfo in COMMODITIES.items():
                r_id = random.choice(reefer_ids)
                base_hrs = corr['base_hours']
                dist = corr['dist_km']
                fuel_rate = corr['fuel_per_km']
                
                target_temp = cinfo['opt_temp']
                cabin_temp = target_temp + np.random.normal(1.2, 0.8)
                rh = np.random.uniform(85.0, 95.0)
                vibration = np.random.uniform(0.15, 0.45)
                transit_hrs = max(1.0, np.random.normal(base_hrs, base_hrs * 0.08))
                sensor_status = 'HEALTHY'
                
                if 145 <= day_idx <= 155 and corr['origin'] == 'Nashik' and corr['dest'] == 'Azadpur Delhi':
                    transit_hrs = np.random.uniform(48.0, 56.0)
                    cabin_temp = target_temp + np.random.uniform(6.5, 11.0)
                    fuel_rate += np.random.uniform(12.0, 18.0)
                    vibration = np.random.uniform(0.65, 0.95)
                
                if 175 <= day_idx <= 180 and corr['dest'] == 'Vashi Mumbai':
                    sensor_status = 'STALE_TRANSMISSION'
                    cabin_temp = -999.0
                    rh = -999.0
                
                if sensor_status == 'HEALTHY':
                    T_kelvin = (cabin_temp + 273.15)
                    R_gas = 8.314
                    k0 = cinfo['k0']
                    Ea = cinfo['Ea']
                    beta = 0.005
                    k_eff = k0 * np.exp(-Ea / (R_gas * T_kelvin)) * 10000.0 * (1.0 + beta * rh)
                    spoilage_pct = float(1.0 - np.exp(-k_eff * transit_hrs * 0.05)) * 100.0
                    spoilage_pct = max(0.5, min(25.0, spoilage_pct))
                else:
                    spoilage_pct = 4.2
                
                total_transit_cost = (dist * fuel_rate) / 10.0
                
                telemetry_records.append(ColdChainTelemetry(
                    telemetry_id=f"TEL-{r_id}-{day_idx}-{corr['origin'][:3]}-{corr['dest'][:3]}",
                    timestamp=f"{date_str}T14:30:00Z",
                    date=date_str,
                    reefer_id=r_id,
                    commodity=comm,
                    origin_mandi=corr['origin'],
                    destination_hub=corr['dest'],
                    transit_hours=round(float(transit_hrs), 2),
                    cabin_temp_c=round(float(cabin_temp), 2),
                    rh_pct=round(float(rh), 2),
                    vibration_index=round(float(vibration), 3),
                    fuel_cost_per_km=round(float(fuel_rate), 2),
                    distance_km=float(dist),
                    total_transit_cost=round(float(total_transit_cost), 2),
                    spoilage_loss_pct=round(float(spoilage_pct), 2),
                    sensor_health_status=sensor_status
                ))
    db.bulk_save_objects(telemetry_records)
    db.commit()
    print(f'Generated {len(telemetry_records)} cold chain telemetry records.')

    export_records = []
    for day_idx in range(181):
        cur_date = start_date + timedelta(days=day_idx)
        date_str = cur_date.strftime('%Y-%m-%d')
        
        for ehub in EXPORT_HUBS:
            for comm in ['Tomato', 'Onion', 'Green Chilli', 'Garlic', 'Ginger']:
                fob = price_tracker[comm]['Vashi Mumbai'] * 1.15
                cif = fob * ehub['cif_multiplier'] + np.random.normal(0, 150)
                freight = ehub['freight_inr_mt']
                mep_tariff = 0.0
                freshness = round(float(np.random.uniform(0.90, 0.99)), 2)
                clearance_days = max(1.0, np.random.normal(ehub['lead_days'], 0.5))
                
                if 160 <= day_idx <= 170 and comm == 'Onion' and 'Dubai' in ehub['hub']:
                    mep_tariff = 550.0
                    cif = fob * 0.92
                
                if 175 <= day_idx <= 180 and 'Nhava Sheva' in ehub['port']:
                    freshness = round(float(np.random.uniform(0.35, 0.55)), 2)
                    clearance_days += 4.5
                
                export_margin_mt = (cif * 10.0) - (fob * 10.0) - freight - (mep_tariff * 83.5)
                
                export_records.append(ExportMaritimeLedger(
                    date=date_str,
                    commodity=comm,
                    origin_port=ehub['port'],
                    destination_hub=ehub['hub'],
                    fob_port_price=round(float(fob), 2),
                    cif_price=round(float(cif), 2),
                    ocean_freight_inr=round(float(freight), 2),
                    mep_tariff_usd=round(float(mep_tariff), 2),
                    export_margin_inr_mt=round(float(export_margin_mt), 2),
                    customs_clearance_days=round(float(clearance_days), 2),
                    data_freshness_score=freshness
                ))
    db.bulk_save_objects(export_records)
    db.commit()
    print(f'Generated {len(export_records)} export maritime records.')

    news_records = [
        ContextualNewsFeed(
            bulletin_id='NEWS-001',
            date=(start_date + timedelta(days=146)).strftime('%Y-%m-%d'),
            headline='NH-44 Corridor Gridlock & Severe Heatwave Grips Northern Transit Route',
            content='Overturned freight carriers and emergency highway resurfacing on NH-44 have caused 24+ hour transit delays. Combined with daytime temperatures exceeding 43C, reefer compressors are operating at peak thermal load between Nashik and Delhi.',
            corridor_affected='Nashik-Azadpur Delhi',
            commodity_affected='Tomato',
            impact_type='LOGISTICS_DISRUPTION',
            sentiment_score=-0.88
        ),
        ContextualNewsFeed(
            bulletin_id='NEWS-002',
            date=(start_date + timedelta(days=148)).strftime('%Y-%m-%d'),
            headline='Azadpur Mandi Tomato Arrivals Plummet by 65%; Spot Prices Soar',
            content='Delhi wholesale traders report critical inventory stockouts as incoming shipments from Maharashtra and Kolar stall in transit. Modal wholesale prices have spiked over ₹3,500/Qtl.',
            corridor_affected='Azadpur Delhi',
            commodity_affected='Tomato',
            impact_type='SUPPLY_GLUT',
            sentiment_score=-0.75
        ),
        ContextualNewsFeed(
            bulletin_id='NEWS-003',
            date=(start_date + timedelta(days=161)).strftime('%Y-%m-%d'),
            headline='DGFT Imposes $550/MT Minimum Export Price on Onions Amid Domestic Market Volatility',
            content='The Directorate General of Foreign Trade (DGFT) notified an immediate $550/MT MEP tariff on all outbound onion shipments to curb domestic inflation, immediately stalling Gulf container bookings at JNPT.',
            corridor_affected='Nhava Sheva-Dubai',
            commodity_affected='Onion',
            impact_type='EXPORT_POLICY',
            sentiment_score=-0.92
        ),
        ContextualNewsFeed(
            bulletin_id='NEWS-004',
            date=(start_date + timedelta(days=163)).strftime('%Y-%m-%d'),
            headline='Lasalgaon Onion Mandi Flooded with Peak Rabi Harvest; Prices Slump to 3-Year Low',
            content='Over 40,000 quintals arrived at Lasalgaon APMC today as farmers offload harvest following export duty news. Farmgate realization has dropped to ₹1,400/Qtl, triggering calls for government market intervention.',
            corridor_affected='Lasalgaon',
            commodity_affected='Onion',
            impact_type='SUPPLY_GLUT',
            sentiment_score=-0.65
        ),
        ContextualNewsFeed(
            bulletin_id='NEWS-005',
            date=(start_date + timedelta(days=176)).strftime('%Y-%m-%d'),
            headline='JNPT Customs EDI Server Outage Causes Maritime Telemetry Lag Across Cold Storage Gates',
            content='A fiber optic sever near Nhava Sheva has degraded automated container gate EDI telemetry and IoT tracking servers. Customs clearance latency has spiked from 1.5 days to over 5 days.',
            corridor_affected='Nhava Sheva',
            commodity_affected='All',
            impact_type='LOGISTICS_DISRUPTION',
            sentiment_score=-0.80
        ),
        ContextualNewsFeed(
            bulletin_id='NEWS-006',
            date=(start_date + timedelta(days=100)).strftime('%Y-%m-%d'),
            headline='Kolar Tomato Clusters Adopt Protected Cultivation; Brix Levels Reach 5.4',
            content='Protected polyhouse cultivation in Kolar district has boosted Grade-A yields and post-harvest shelf life by 3 days, making south-to-north rail corridors highly viable.',
            corridor_affected='Kolar-Bangalore',
            commodity_affected='Tomato',
            impact_type='CLIMATE_HEATWAVE',
            sentiment_score=0.72
        )
    ]
    db.bulk_save_objects(news_records)
    db.commit()
    print(f'Generated {len(news_records)} contextual news bulletins.')
    
    db.close()
    print('Data synthesis complete! SQLite database hyperopt.db is fully populated.')

if __name__ == '__main__':
    generate_dataset()
