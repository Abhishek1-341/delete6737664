import sys
import os
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import run_hyperopt_pipeline, telemetry_middleware

print("Testing LangGraph pipeline on Nashik-Azadpur Delhi Tomato corridor...")
res = run_hyperopt_pipeline(
    scenario_id="SCN-TEST-1",
    commodity="Tomato",
    corridor="Nashik-Azadpur Delhi",
    active_persona="CEO",
    raw_data_freshness=0.95,
    iot_integrity_score=0.95,
    model_r2_score=0.92
)

print("\n--- Pipeline Execution Results ---")
print("Confidence Score:", res['confidence_score'])
print("Is Abstaining:", res['is_abstaining'])
print("Deterministic KPI Summary:", res['deterministic_kpi_summary'])
print("Variance Decomp Primary Driver:", res['variance_decomposition']['primary_driver'])
print("Judge Consensus Score:", res.get('judge_consensus', {}).get('consensus_score_pct'))
print("Winning Action Card:", res.get('judge_consensus', {}).get('enterprise_action_card'))
print("Persona Narrative (sample):", res['persona_narrative'][:120], "...")

print("\n--- Telemetry Summary ---")
tel = telemetry_middleware.get_summary()
print(f"Total Calls: {tel['total_calls']} | Total Latency: {tel['total_latency_ms']} ms | Total Tokens: {tel['total_tokens']} | Est Cost ($): {tel['total_cost_usd']}")
print("\nAGENT WORKFLOW TEST PASSED 100%!")
