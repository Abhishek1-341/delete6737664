import time
import os
from datetime import datetime

class TelemetryMiddleware:
    """
    Telemetry and observability middleware tracking request latency,
    multi-tier token usage across Gemini models, and dollar cost accounting.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.logs = []
            cls._instance.cost_rates = {
                'tier1_flash_lite': {'input': 0.000075 / 1000.0, 'output': 0.00030 / 1000.0},
                'tier2_flash': {'input': 0.00010 / 1000.0, 'output': 0.00040 / 1000.0},
                'tier3_pro': {'input': 0.00125 / 1000.0, 'output': 0.00500 / 1000.0}
            }
        return cls._instance

    def log_call(self, tier: str, model_name: str, input_tokens: int, output_tokens: int, latency_ms: float, caller_node: str):
        tier_key = f'tier{tier}' if not tier.startswith('tier') else tier
        if tier_key not in self.cost_rates:
            tier_key = 'tier2_flash'
            
        input_cost = input_tokens * self.cost_rates[tier_key]['input']
        output_cost = output_tokens * self.cost_rates[tier_key]['output']
        total_cost = input_cost + output_cost
        
        entry = {
            'timestamp': datetime.now().isoformat(),
            'tier': tier_key,
            'model_name': model_name,
            'caller_node': caller_node,
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'total_tokens': input_tokens + output_tokens,
            'latency_ms': round(latency_ms, 2),
            'cost_usd': round(total_cost, 6)
        }
        self.logs.append(entry)
        return entry

    def get_summary(self) -> dict:
        if not self.logs:
            return {
                'total_calls': 0,
                'total_latency_ms': 0.0,
                'total_input_tokens': 0,
                'total_output_tokens': 0,
                'total_tokens': 0,
                'total_cost_usd': 0.0,
                'tier_breakdown': {
                    'tier1_flash_lite': {'calls': 0, 'tokens': 0, 'cost_usd': 0.0},
                    'tier2_flash': {'calls': 0, 'tokens': 0, 'cost_usd': 0.0},
                    'tier3_pro': {'calls': 0, 'tokens': 0, 'cost_usd': 0.0}
                }
            }
            
        total_latency = sum(l['latency_ms'] for l in self.logs)
        total_in = sum(l['input_tokens'] for l in self.logs)
        total_out = sum(l['output_tokens'] for l in self.logs)
        total_cost = sum(l['cost_usd'] for l in self.logs)
        
        breakdown = {
            'tier1_flash_lite': {'calls': 0, 'tokens': 0, 'cost_usd': 0.0},
            'tier2_flash': {'calls': 0, 'tokens': 0, 'cost_usd': 0.0},
            'tier3_pro': {'calls': 0, 'tokens': 0, 'cost_usd': 0.0}
        }
        
        for l in self.logs:
            t = l['tier']
            if t in breakdown:
                breakdown[t]['calls'] += 1
                breakdown[t]['tokens'] += l['total_tokens']
                breakdown[t]['cost_usd'] += l['cost_usd']
                
        for t in breakdown:
            breakdown[t]['cost_usd'] = round(breakdown[t]['cost_usd'], 6)
            
        return {
            'total_calls': len(self.logs),
            'total_latency_ms': round(total_latency, 2),
            'total_input_tokens': total_in,
            'total_output_tokens': total_out,
            'total_tokens': total_in + total_out,
            'total_cost_usd': round(total_cost, 6),
            'tier_breakdown': breakdown,
            'latest_logs': self.logs[-5:]
        }

telemetry_middleware = TelemetryMiddleware()
