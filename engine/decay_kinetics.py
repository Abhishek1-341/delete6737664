import numpy as np

# Gas constant R in J/(mol * K)
R_GAS = 8.314

COMMODITY_KINETIC_PARAMS = {
    "Tomato": {
        "k_ref": 0.0011,          # Reference decay rate per hour at T_ref
        "Ea": 48000.0,            # Activation energy J/mol
        "beta": 0.015,            # Humidity stress sensitivity
        "opt_temp_c": 12.0,       # Optimum holding temperature
        "opt_rh_pct": 85.0,
        "base_shelf_life_days": 7.0,
        "max_tolerable_temp_c": 38.0
    },
    "Onion": {
        "k_ref": 0.00028,
        "Ea": 38000.0,
        "beta": 0.008,
        "opt_temp_c": 2.0,
        "opt_rh_pct": 70.0,
        "base_shelf_life_days": 45.0,
        "max_tolerable_temp_c": 35.0
    },
    "Potato": {
        "k_ref": 0.00022,
        "Ea": 35000.0,
        "beta": 0.006,
        "opt_temp_c": 4.0,
        "opt_rh_pct": 85.0,
        "base_shelf_life_days": 60.0,
        "max_tolerable_temp_c": 30.0
    },
    "Green Chilli": {
        "k_ref": 0.00095,
        "Ea": 45000.0,
        "beta": 0.018,
        "opt_temp_c": 8.0,
        "opt_rh_pct": 90.0,
        "base_shelf_life_days": 10.0,
        "max_tolerable_temp_c": 36.0
    },
    "Garlic": {
        "k_ref": 0.00015,
        "Ea": 32000.0,
        "beta": 0.005,
        "opt_temp_c": 1.0,
        "opt_rh_pct": 65.0,
        "base_shelf_life_days": 90.0,
        "max_tolerable_temp_c": 32.0
    },
    "Ginger": {
        "k_ref": 0.00035,
        "Ea": 39000.0,
        "beta": 0.010,
        "opt_temp_c": 12.0,
        "opt_rh_pct": 80.0,
        "base_shelf_life_days": 50.0,
        "max_tolerable_temp_c": 34.0
    }
}

class BiophysicalDecayKinetics:
    """
    Biophysical shelf-life decay model based on modified Arrhenius kinetic equations.
    Models respiration rate acceleration, physiological weight loss, and microbial decay
    under non-ideal cold-chain thermal and relative humidity stress.
    """
    def __init__(self, commodity: str):
        if commodity not in COMMODITY_KINETIC_PARAMS:
            self.params = COMMODITY_KINETIC_PARAMS["Tomato"]
        else:
            self.params = COMMODITY_KINETIC_PARAMS[commodity]
        self.commodity = commodity

    def get_effective_reaction_rate(self, temp_c: float, rh_pct: float) -> float:
        """
        Computes k_eff(T, RH) = k_ref * exp( (Ea / R) * (1/T_ref - 1/T) ) * (1 + beta * max(0, RH - opt_rh))
        """
        t_ref_k = self.params["opt_temp_c"] + 273.15
        temp_k = max(260.0, temp_c + 273.15)
        
        k_ref = self.params["k_ref"]
        Ea = self.params["Ea"]
        beta = self.params["beta"]
        opt_rh = self.params["opt_rh_pct"]
        
        arrhenius_factor = np.exp((Ea / R_GAS) * ((1.0 / t_ref_k) - (1.0 / temp_k)))
        rh_excess = max(0.0, rh_pct - opt_rh)
        rh_stress_factor = 1.0 + (beta * rh_excess)
        
        k_eff = k_ref * arrhenius_factor * rh_stress_factor
        return float(k_eff)

    def compute_transit_decay(
        self,
        cabin_temp_c: float,
        rh_pct: float,
        transit_hours: float
    ) -> dict:
        """
        Calculates spoilage loss percentage during reefer transit.
        L(t) = 1 - exp(-k_eff * transit_hours)
        """
        if cabin_temp_c < -100:  # Sensor failure / stale marker
            return {
                "spoilage_loss_pct": 4.2,
                "decay_severity": "UNKNOWN_SENSOR_OFFLINE",
                "remaining_shelf_life_days": 0.0,
                "k_eff": 0.0
            }
            
        k_eff = self.get_effective_reaction_rate(cabin_temp_c, rh_pct)
        spoilage_fraction = 1.0 - np.exp(-k_eff * transit_hours)
        spoilage_pct = float(np.clip(spoilage_fraction * 100.0, 0.5, 40.0))
        
        # Shelf life degradation
        temp_acceleration = max(1.0, 1.0 + (cabin_temp_c - self.params["opt_temp_c"]) * 0.15)
        shelf_life_consumed_days = (transit_hours / 24.0) * temp_acceleration
        remaining_shelf_life = max(0.0, self.params["base_shelf_life_days"] - shelf_life_consumed_days)
        
        severity = "NORMAL"
        if spoilage_pct > 8.0:
            severity = "CRITICAL_SPOILAGE"
        elif spoilage_pct > 4.5:
            severity = "ELEVATED_DECAY"
            
        return {
            "spoilage_loss_pct": round(spoilage_pct, 2),
            "decay_severity": severity,
            "remaining_shelf_life_days": round(remaining_shelf_life, 1),
            "k_eff": round(k_eff, 6),
            "shelf_life_consumed_days": round(shelf_life_consumed_days, 1)
        }

    def compute_storage_decay(
        self,
        storage_temp_c: float,
        rh_pct: float,
        holding_days: float
    ) -> dict:
        """
        Calculates cumulative decay loss over holding duration tau in controlled cold storage.
        """
        transit_equivalent_hours = holding_days * 24.0
        # In CA storage, respiration is slowed by 40% due to controlled O2/CO2
        k_eff = self.get_effective_reaction_rate(storage_temp_c, rh_pct) * 0.60
        spoilage_fraction = 1.0 - np.exp(-k_eff * transit_equivalent_hours)
        spoilage_pct = float(np.clip(spoilage_fraction * 100.0, 0.2, 50.0))
        
        grade_a_retention = float(np.clip(np.exp(-k_eff * transit_equivalent_hours * 0.8), 0.2, 0.98))
        
        return {
            "holding_days": holding_days,
            "spoilage_loss_pct": round(spoilage_pct, 2),
            "grade_a_retention_ratio": round(grade_a_retention, 3),
            "grade_b_ratio": round((1.0 - grade_a_retention) * 0.8, 3),
            "direct_waste_ratio": round((1.0 - grade_a_retention) * 0.2, 3),
            "k_eff": round(k_eff, 6)
        }

    def simulate_decay_curve(
        self,
        temp_c: float,
        rh_pct: float,
        max_days: int = 30
    ) -> list:
        """
        Generates daily time-series trajectory of cumulative spoilage % over max_days.
        """
        curve = []
        for day in range(1, max_days + 1):
            res = self.compute_storage_decay(temp_c, rh_pct, float(day))
            curve.append({
                "day": day,
                "spoilage_pct": res["spoilage_loss_pct"],
                "grade_a_retention": res["grade_a_retention_ratio"]
            })
        return curve

    def calculate_financial_writedown(
        self,
        volume_mt: float,
        price_per_mt: float,
        spoilage_pct: float,
        grade_a_loss_pct: float = 0.0
    ) -> dict:
        """
        Computes exact financial write-down in INR from physical spoilage and grade downgrades.
        """
        direct_spoilage_mt = volume_mt * (spoilage_pct / 100.0)
        direct_spoilage_loss_inr = direct_spoilage_mt * price_per_mt
        
        downgraded_volume_mt = volume_mt * (grade_a_loss_pct / 100.0)
        downgrade_penalty_inr = downgraded_volume_mt * (price_per_mt * 0.25)
        
        total_loss_inr = direct_spoilage_loss_inr + downgrade_penalty_inr
        net_salvage_volume_mt = max(0.0, volume_mt - direct_spoilage_mt)
        
        return {
            "volume_mt": volume_mt,
            "direct_spoilage_mt": round(direct_spoilage_mt, 2),
            "direct_spoilage_loss_inr": round(direct_spoilage_loss_inr, 2),
            "downgrade_penalty_inr": round(downgrade_penalty_inr, 2),
            "total_financial_loss_inr": round(total_loss_inr, 2),
            "net_salvage_volume_mt": round(net_salvage_volume_mt, 2),
            "realized_value_inr": round((volume_mt * price_per_mt) - total_loss_inr, 2)
        }
