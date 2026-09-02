import json
from agent.state import HyperoptAgentState
from agent.llm_factory import llm_factory
from agent.telemetry import telemetry_middleware

PERSONA_RBAC_POLICY = {
    'CEO': {
        'role_title': 'Chief Executive Officer',
        'masked_keys': [],
        'focus_areas': ['Enterprise EBITDA', 'Capital at Risk', 'Consensus Voting', 'Strategic Hedging']
    },
    'Procurement Manager': {
        'role_title': 'Procurement & Farmgate Operations Head',
        'masked_keys': ['freight_rate_inr', 'ocean_freight_cif', 'export_fob_price', 'cif_dubai', 'cif_singapore'],
        'focus_areas': ['Contract Volume Allocation', 'Farmer Side-Selling Default', 'Brix Quality Compliance', 'Blending Cost']
    },
    'Transportation Manager': {
        'role_title': 'Fleet & Reefer Cold-Chain Logistics Head',
        'masked_keys': ['farmer_contract_margin', 'export_fob_price', 'cif_dubai', 'cif_singapore', 'contract_agreed_floor_price', 'farmer_id'],
        'focus_areas': ['Reefer Thermal Integrity', 'Transit Dwell Times', 'Corridor Rerouting', 'Spoilage Minimization']
    },
    'Storage Manager': {
        'role_title': 'Cold Storage & Inventory Management Head',
        'masked_keys': ['freight_rate_inr', 'ocean_freight_cif', 'farmer_id', 'contract_agreed_floor_price', 'cif_dubai'],
        'focus_areas': ['CA Storage Holding Days', 'Arrhenius Decay Retention', 'Energy Costs', 'Stock Quality Preservation']
    },
    'Distribution Manager': {
        'role_title': 'Wholesale & Export Commercial Distribution Head',
        'masked_keys': ['farmer_id', 'contract_agreed_floor_price', 'farmer_name', 'procurement_discount_pct'],
        'focus_areas': ['Metro Wholesale Realizations', 'Export CIF Spreads', 'Customer Fulfillment', 'Channel Allocation']
    }
}

def persona_translation_node(state: HyperoptAgentState) -> HyperoptAgentState:
    """
    PersonaTranslationNode:
    1. Enforces column-level RBAC data masking according to the user persona.
    2. Translates quantitative conclusions and agent consensus into persona-tailored operational narratives.
    3. Attaches end-to-end execution telemetry summary.
    """
    persona = state.get('active_persona', 'CEO')
    policy = PERSONA_RBAC_POLICY.get(persona, PERSONA_RBAC_POLICY['CEO'])
    
    # 1. Apply RBAC Masking to Deterministic Data
    raw_kpis = state.get('deterministic_kpi_summary', {}).copy()
    masked_data = {}
    for k, v in raw_kpis.items():
        if k in policy['masked_keys']:
            masked_data[k] = "[RESTRICTED_BY_RBAC]"
        else:
            masked_data[k] = v
    state['masked_view_data'] = masked_data
    
    # Handle Abstention Case Narrative
    if state.get('is_abstaining', False):
        state['persona_narrative'] = f"**[DATA INTEGRITY ALERT - ACTION BLOCKED]**\n\nRole View: {policy['role_title']}\n\n{state.get('human_verification_prompt')}\n\n*Reason for System Abstention:* {state.get('abstention_reason')}"
        state['telemetry_summary'] = telemetry_middleware.get_summary()
        return state

    # 2. Generate Persona Narrative with Tier 2 Gemini
    action_card = state.get('judge_consensus', {}).get('enterprise_action_card', {})
    decomp = state.get('variance_decomposition', {})
    
    sys_persona = f"""You are the Executive Narrative Synthesizer for Hyperopt.
Target Persona: {persona} ({policy['role_title']}).
Your mandate is to craft a crisp, role-specific operational narrative explaining what happened, why it happened (citing deterministic mathematical models), and what exact steps this persona must execute.
Focus areas for this role: {', '.join(policy['focus_areas'])}.
Do not disclose masked data fields: {policy['masked_keys']}."""

    user_persona_prompt = f"""Commodity: {state.get('commodity')}
Corridor: {state.get('corridor')}
Primary Variance Driver: {decomp.get('primary_driver')} ({decomp.get('pct_change_nrm')}%)
Consensus Score: {state.get('judge_consensus', {}).get('consensus_score_pct', 85)}%
Enterprise Action Card: {json.dumps(action_card)}

Deliver the persona-tailored briefing."""

    narrative = llm_factory.invoke("tier2_flash", sys_persona, user_persona_prompt, caller_node=f"persona_{persona.lower().replace(' ', '_')}")
    state['persona_narrative'] = narrative
    
    # 3. Attach Execution Telemetry
    state['telemetry_summary'] = telemetry_middleware.get_summary()
    return state
