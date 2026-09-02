import sys
import os
import numpy as np
from scipy.optimize import linprog

class ProcurementOptimizer:
    """
    Linear Programming (LP) Procurement Optimizer balancing APMC Spot Mandi procurement
    versus Forward Contract Farming under quality constraints and farmer side-selling default risk.
    """
    def __init__(self, commodity: str):
        self.commodity = commodity

    def optimize_procurement(
        self,
        target_volume_mt: float,
        spot_mandi_price_inr_qtl: float,
        spot_mandi_avail_mt: float,
        spot_brix: float,
        spot_moisture: float,
        spot_grade_a_ratio: float,
        farmers_data: list,
        min_grade_a_pct: float = 0.80,
        min_brix: float = 4.5,
        max_moisture: float = 95.0
    ) -> dict:
        """
        Solves LP optimization minimizing total procurement cost subject to:
        - Volume constraint >= target_volume_mt
        - Quality blending constraints (Brix, Moisture, Grade A)
        - Capacity limits
        - Default risk penalty adjustment
        """
        # Variables: [x_mandi, x_farmer_1, x_farmer_2, ..., x_farmer_n]
        n_farmers = len(farmers_data)
        n_vars = 1 + n_farmers
        
        # Effective cost coefficients (c)
        # Convert INR/Qtl to INR/MT (1 MT = 10 Qtl)
        c_mandi = spot_mandi_price_inr_qtl * 10.0
        c_vec = [c_mandi]
        
        for f in farmers_data:
            floor_price_mt = f['floor_price_qtl'] * 10.0
            # Side-selling penalty if spot > floor price
            if spot_mandi_price_inr_qtl > f['floor_price_qtl']:
                price_ratio = spot_mandi_price_inr_qtl / f['floor_price_qtl']
                default_risk = min(0.65, max(0.02, (price_ratio - 1.0) * 1.2))
                # Risk penalty: expected cost of emergency spot replenishment
                risk_penalty_mt = default_risk * (c_mandi - floor_price_mt)
            else:
                default_risk = 0.02
                risk_penalty_mt = 0.0
                
            effective_cost_mt = floor_price_mt + risk_penalty_mt
            c_vec.append(effective_cost_mt)
            
        # Inequality constraints: A_ub @ x <= b_ub
        # 1. Volume constraint: - (x_mandi + sum(x_f)) <= -target_volume_mt
        # 2. Min Brix constraint: - (spot_brix * x_mandi + sum(brix_f * x_f)) <= - min_brix * target_volume_mt
        # 3. Max Moisture: spot_moist * x_mandi + sum(moist_f * x_f) <= max_moisture * target_volume_mt
        # 4. Min Grade A ratio: - (spot_grade_a * x_mandi + sum(grade_a_f * x_f)) <= - min_grade_a_pct * target_volume_mt
        
        A_ub = []
        b_ub = []
        
        # 1. Total Volume
        A_ub.append([-1.0] * n_vars)
        b_ub.append(-target_volume_mt)
        
        # 2. Brix constraint
        brix_coeffs = [-spot_brix] + [-f.get('brix', 4.5) for f in farmers_data]
        A_ub.append(brix_coeffs)
        b_ub.append(-min_brix * target_volume_mt)
        
        # 3. Moisture constraint
        moist_coeffs = [spot_moisture] + [f.get('moisture', 90.0) for f in farmers_data]
        A_ub.append(moist_coeffs)
        b_ub.append(max_moisture * target_volume_mt)
        
        # 4. Grade A constraint
        grade_coeffs = [-spot_grade_a_ratio] + [-f.get('grade_a_ratio', 0.85) for f in farmers_data]
        A_ub.append(grade_coeffs)
        b_ub.append(-min_grade_a_pct * target_volume_mt)
        
        # Variable Bounds: (0, capacity)
        bounds = [(0, spot_mandi_avail_mt)]
        for f in farmers_data:
            bounds.append((0, f.get('capacity_mt', 50.0)))
            
        res = linprog(
            c=c_vec,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=bounds,
            method='highs'
        )
        
        if res.success:
            allocated_mandi = float(res.x[0])
            farmer_allocations = []
            for i, f in enumerate(farmers_data):
                alloc = float(res.x[1 + i])
                if alloc > 0.01:
                    farmer_allocations.append({
                        'farmer_id': f['farmer_id'],
                        'farmer_name': f.get('farmer_name', f['farmer_id']),
                        'allocated_volume_mt': round(alloc, 2),
                        'floor_price_qtl': f['floor_price_qtl'],
                        'effective_cost_mt': round(c_vec[1 + i], 2),
                        'brix': f.get('brix', 4.5),
                        'moisture': f.get('moisture', 90.0)
                    })
            
            total_allocated = float(np.sum(res.x))
            blended_cost_mt = float(res.fun / total_allocated) if total_allocated > 0 else 0.0
            blended_brix = float((spot_brix * allocated_mandi + sum(f['brix'] * res.x[1+i] for i, f in enumerate(farmers_data))) / total_allocated)
            blended_moisture = float((spot_moisture * allocated_mandi + sum(f['moisture'] * res.x[1+i] for i, f in enumerate(farmers_data))) / total_allocated)
            blended_grade_a = float((spot_grade_a_ratio * allocated_mandi + sum(f.get('grade_a_ratio', 0.85) * res.x[1+i] for i, f in enumerate(farmers_data))) / total_allocated)
            
            return {
                'status': 'OPTIMAL',
                'target_volume_mt': target_volume_mt,
                'total_allocated_mt': round(total_allocated, 2),
                'total_procurement_cost_inr': round(float(res.fun), 2),
                'blended_procurement_cost_mt': round(blended_cost_mt, 2),
                'blended_procurement_cost_qtl': round(blended_cost_mt / 10.0, 2),
                'mandi_spot_allocation_mt': round(allocated_mandi, 2),
                'mandi_spot_share_pct': round((allocated_mandi / total_allocated) * 100.0, 1),
                'contract_farming_allocation_mt': round(total_allocated - allocated_mandi, 2),
                'contract_farming_share_pct': round(((total_allocated - allocated_mandi) / total_allocated) * 100.0, 1),
                'blended_brix': round(blended_brix, 2),
                'blended_moisture_pct': round(blended_moisture, 2),
                'blended_grade_a_pct': round(blended_grade_a * 100.0, 1),
                'farmer_allocations': farmer_allocations
            }
        else:
            return {
                'status': 'INFEASIBLE',
                'message': res.message,
                'fallback_mandi_allocation_mt': target_volume_mt,
                'fallback_cost_mt': c_mandi
            }
