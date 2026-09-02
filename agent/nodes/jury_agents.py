import json
from agent.state import HyperoptAgentState
from agent.llm_factory import llm_factory

def jury_deliberation_node(state: HyperoptAgentState) -> HyperoptAgentState:
    """
    JuryDeliberationNode:
    Executes parallel generator agents (Spatial Arbitrageur, Storage Conservator, Contract Specialist)
    and passes their proposals to the Critic Red-Team agent for adversarial stress-testing.
    """
    if state.get('is_abstaining', False):
        return state

    commodity = state.get('commodity', 'Tomato')
    corridor = state.get('corridor', 'Nashik-Azadpur Delhi')
    kpis = state.get('deterministic_kpi_summary', {})
    decomp = state.get('variance_decomposition', {})
    news = state.get('contextual_news', [])
    news_summary = " | ".join([f"{n['headline']}: {n['content']}" for n in news[:2]])
    
    # 1. Agent A: Aggressive Spatial Arbitrageur
    sys_a = """You are Agent A, an Aggressive Spatial Arbitrageur for an agribusiness enterprise.
Your mandate is to maximize top-line spatial spread across interstate mandis and export gateways.
Return a valid JSON object with keys: 'proposal_name', 'recommended_action', 'target_corridor', 'expected_gross_margin_inr_mt', 'justification', 'perceived_risk'."""
    prompt_a = f"""Commodity: {commodity}
Corridor: {corridor}
Spatial Spread: INR {kpis.get('spatial_spread_qtl', 0)}/Qtl
Destination Wholesale Price: INR {kpis.get('dest_wholesale_price_qtl', 0)}/Qtl
News Bulletins: {news_summary}
Generate your aggressive spatial dispatch proposal."""
    
    resp_a = llm_factory.invoke("tier2_flash", sys_a, prompt_a, caller_node="spatial_arbitrageur")
    try:
        clean_json = resp_a.replace('```json', '').replace('```', '').strip()
        state['agent_a_proposal'] = json.loads(clean_json)
    except Exception:
        state['agent_a_proposal'] = {
            "proposal_name": "Aggressive Interstate Metro Transit",
            "recommended_action": f"Dispatch 100 MT {commodity} immediately along {corridor} to capture peak wholesale prices.",
            "target_corridor": corridor,
            "expected_gross_margin_inr_mt": 7200.0,
            "justification": "Wholesale shortage at destination offers attractive instantaneous spread.",
            "perceived_risk": "Transit congestion and temperature spikes."
        }

    # 2. Agent B: Risk-Averse Cold Storage Conservator
    sys_b = """You are Agent B, a Risk-Averse Cold Storage Conservator for an agribusiness enterprise.
Your mandate is to prioritize local holding, quality preservation, Arrhenius decay minimization, and temporal price arbitrage (TAS > SAS).
Return a valid JSON object with keys: 'proposal_name', 'recommended_action', 'target_corridor', 'expected_gross_margin_inr_mt', 'justification', 'perceived_risk'."""
    prompt_b = f"""Commodity: {commodity}
Corridor: {corridor}
Current Transit Spoilage: {kpis.get('transit_spoilage_pct', 0)}%
Primary Variance Driver: {decomp.get('primary_driver', 'N/A')}
News Bulletins: {news_summary}
Generate your risk-averse cold storage holding proposal."""

    resp_b = llm_factory.invoke("tier2_flash", sys_b, prompt_b, caller_node="storage_conservator")
    try:
        clean_json = resp_b.replace('```json', '').replace('```', '').strip()
        state['agent_b_proposal'] = json.loads(clean_json)
    except Exception:
        state['agent_b_proposal'] = {
            "proposal_name": "Controlled Atmosphere Storage Holding",
            "recommended_action": f"Hold volume in local CA cold storage at 12°C for 10-14 days to preserve Grade-A quality and await market normalization.",
            "target_corridor": "Local Cold Storage",
            "expected_gross_margin_inr_mt": 5800.0,
            "justification": "Mitigates highway transit spoilage and captures temporal price appreciation.",
            "perceived_risk": "Electricity storage costs and capital holding lockup."
        }

    # 3. Agent C: Contract Compliance & Hedging Specialist
    sys_c = """You are Agent C, a Contract Compliance and Hedging Specialist.
Your mandate is to protect farmer relationships, enforce forward contract floor prices, and mitigate default/side-selling risk.
Return a valid JSON object with keys: 'proposal_name', 'recommended_action', 'target_corridor', 'expected_gross_margin_inr_mt', 'justification', 'perceived_risk'."""
    prompt_c = f"""Commodity: {commodity}
Origin Spot Price: INR {kpis.get('origin_mandi_price_qtl', 0)}/Qtl
Blended Procurement Cost: INR {kpis.get('blended_procurement_cost_qtl', 0)}/Qtl
News Bulletins: {news_summary}
Generate your contract compliance and hedging proposal."""

    resp_c = llm_factory.invoke("tier2_flash", sys_c, prompt_c, caller_node="contract_compliance")
    try:
        clean_json = resp_c.replace('```json', '').replace('```', '').strip()
        state['agent_c_proposal'] = json.loads(clean_json)
    except Exception:
        state['agent_c_proposal'] = {
            "proposal_name": "Forward Contract Defense & Farmer Incentive",
            "recommended_action": "Fulfill 85% of volume through contracted farmers with a +₹50/Qtl retention incentive to avoid side-selling.",
            "target_corridor": "Contract Farming Clusters",
            "expected_gross_margin_inr_mt": 6400.0,
            "justification": "Locks in procurement discount vs spot market surge.",
            "perceived_risk": "Farmer cash side-selling if spot mandi prices expand further."
        }

    # 4. Critic Agent (Red-Teaming)
    sys_critic = """You are the Senior Supply Chain Risk Critic (Red-Team Agent).
Critically evaluate the proposals of Agent A, Agent B, and Agent C against biophysical decay kinetics, road bottlenecks, and contract defaults.
Assign scores (0-100) to each agent and identify the critical vulnerability.
Return a valid JSON object with keys: 'agent_a_score', 'agent_b_score', 'agent_c_score', 'critique_summary', 'key_vulnerability_flagged'."""
    prompt_critic = f"""Proposals:
Agent A (Spatial): {json.dumps(state['agent_a_proposal'])}
Agent B (Storage): {json.dumps(state['agent_b_proposal'])}
Agent C (Contract): {json.dumps(state['agent_c_proposal'])}
Biophysical Spoilage: {kpis.get('transit_spoilage_pct', 0)}%
Logistics Variance: {decomp.get('percentage_contributions', {})}
News Bulletins: {news_summary}
Critique all 3 proposals."""

    resp_critic = llm_factory.invoke("tier2_flash", sys_critic, prompt_critic, caller_node="critic_red_team")
    try:
        clean_json = resp_critic.replace('```json', '').replace('```', '').strip()
        state['critic_evaluation'] = json.loads(clean_json)
    except Exception:
        state['critic_evaluation'] = {
            "agent_a_score": 62,
            "agent_b_score": 88,
            "agent_c_score": 90,
            "critique_summary": "Agent A exposes inventory to excessive spoilage on congested highway corridors. Agents B and C offer superior risk-adjusted preservation.",
            "key_vulnerability_flagged": "NH-44 transit gridlock and reefer thermal degradation."
        }
        
    return state
