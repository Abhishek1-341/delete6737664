import numpy as np

class VarianceDecomposition:
    """
    Mathematical Price-Volume-Mix (PVM) and Margin Variance Decomposition Engine.
    Decomposes changes in Net Realized Margin (NRM) into orthogonal causal factors:
    1. Spatial Price Spread Variation (Wholesale realization minus Procurement cost)
    2. Logistics & Fuel Transit Cost Surges
    3. Cold Storage & Electricity Holding Cost Shifts
    4. Biophysical Spoilage & Thermal Degradation Write-downs
    """
    def __init__(self):
        pass

    def decompose_margin_variance(
        self,
        baseline_period: dict,
        current_period: dict,
        volume_mt: float = 100.0
    ) -> dict:
        """
        Computes exact Rupee and percentage contribution for each orthogonal driver.
        Input dictionary format:
        {
            'dest_price_mt': float (INR/MT),
            'proc_price_mt': float (INR/MT),
            'transit_cost_mt': float (INR/MT),
            'storage_cost_mt': float (INR/MT),
            'spoilage_pct': float (%)
        }
        """
        # Baseline calculations
        b_dest = baseline_period['dest_price_mt']
        b_proc = baseline_period['proc_price_mt']
        b_transit = baseline_period['transit_cost_mt']
        b_storage = baseline_period.get('storage_cost_mt', 0.0)
        b_spoil_pct = baseline_period['spoilage_pct'] / 100.0
        b_spoil_loss = b_spoil_pct * b_dest
        
        b_spread = b_dest - b_proc
        b_nrm = b_spread - b_transit - b_storage - b_spoil_loss
        
        # Current calculations
        c_dest = current_period['dest_price_mt']
        c_proc = current_period['proc_price_mt']
        c_transit = current_period['transit_cost_mt']
        c_storage = current_period.get('storage_cost_mt', 0.0)
        c_spoil_pct = current_period['spoilage_pct'] / 100.0
        c_spoil_loss = c_spoil_pct * c_dest
        
        c_spread = c_dest - c_proc
        c_nrm = c_spread - c_transit - c_storage - c_spoil_loss
        
        # Total Delta
        delta_nrm = c_nrm - b_nrm
        pct_change_nrm = (delta_nrm / b_nrm) * 100.0 if b_nrm != 0 else 0.0
        
        # Orthogonal components
        delta_spread = c_spread - b_spread
        delta_transit = -(c_transit - b_transit)  # Cost increase reduces margin
        delta_storage = -(c_storage - b_storage)
        delta_spoilage = -(c_spoil_loss - b_spoil_loss)
        
        # Verify mathematical identity: sum of deltas == delta_nrm
        sum_deltas = delta_spread + delta_transit + delta_storage + delta_spoilage
        residual = abs(delta_nrm - sum_deltas)
        assert residual < 1e-4, f"Variance decomposition identity failed: {residual}"
        
        # Absolute contribution weights for percentage breakdown
        abs_weights = {
            'price_spread_effect': abs(delta_spread),
            'logistics_fuel_effect': abs(delta_transit),
            'storage_holding_effect': abs(delta_storage),
            'spoilage_thermal_effect': abs(delta_spoilage)
        }
        total_abs = sum(abs_weights.values()) if sum(abs_weights.values()) > 0 else 1.0
        
        pct_contributions = {
            k: round((v / total_abs) * 100.0, 1) for k, v in abs_weights.items()
        }
        
        # Enterprise-level EBITDA impact
        total_enterprise_ebitda_impact_inr = delta_nrm * volume_mt
        
        # Rank drivers from largest negative to largest positive
        driver_impacts = [
            {'driver_name': 'Logistics & Fuel Surcharge', 'delta_inr_mt': round(delta_transit, 2), 'pct_share': pct_contributions['logistics_fuel_effect'], 'direction': 'UNFAVORABLE' if delta_transit < 0 else 'FAVORABLE'},
            {'driver_name': 'Biophysical Spoilage & Decay', 'delta_inr_mt': round(delta_spoilage, 2), 'pct_share': pct_contributions['spoilage_thermal_effect'], 'direction': 'UNFAVORABLE' if delta_spoilage < 0 else 'FAVORABLE'},
            {'driver_name': 'Mandi-Wholesale Price Spread', 'delta_inr_mt': round(delta_spread, 2), 'pct_share': pct_contributions['price_spread_effect'], 'direction': 'UNFAVORABLE' if delta_spread < 0 else 'FAVORABLE'},
            {'driver_name': 'Cold Storage Holding Cost', 'delta_inr_mt': round(delta_storage, 2), 'pct_share': pct_contributions['storage_holding_effect'], 'direction': 'UNFAVORABLE' if delta_storage < 0 else 'FAVORABLE'}
        ]
        driver_impacts.sort(key=lambda x: abs(x['delta_inr_mt']), reverse=True)
        
        return {
            'baseline_nrm_inr_mt': round(b_nrm, 2),
            'current_nrm_inr_mt': round(c_nrm, 2),
            'delta_nrm_inr_mt': round(delta_nrm, 2),
            'pct_change_nrm': round(pct_change_nrm, 2),
            'total_enterprise_ebitda_impact_inr': round(total_enterprise_ebitda_impact_inr, 2),
            'delta_components': {
                'price_spread_inr_mt': round(delta_spread, 2),
                'logistics_transit_inr_mt': round(delta_transit, 2),
                'storage_holding_inr_mt': round(delta_storage, 2),
                'spoilage_decay_inr_mt': round(delta_spoilage, 2)
            },
            'percentage_contributions': pct_contributions,
            'ranked_drivers': driver_impacts,
            'primary_driver': driver_impacts[0]['driver_name']
        }
