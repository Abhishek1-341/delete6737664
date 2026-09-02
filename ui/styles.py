def get_custom_css():
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .hyperopt-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        padding: 24px;
        border-radius: 12px;
        color: #F8FAFC;
        margin-bottom: 24px;
        border-left: 6px solid #38BDF8;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.08);
    }
    
    .kpi-title {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 4px;
    }
    .kpi-delta-positive {
        font-size: 0.85rem;
        font-weight: 600;
        color: #10B981;
    }
    .kpi-delta-negative {
        font-size: 0.85rem;
        font-weight: 600;
        color: #EF4444;
    }
    
    .action-card {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 20px;
        margin: 16px 0;
        border-left: 5px solid #6366F1;
    }
    
    .alert-banner-critical {
        background: #FEF2F2;
        border-left: 5px solid #EF4444;
        color: #991B1B;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 16px;
        font-weight: 500;
    }
    .alert-banner-warning {
        background: #FFFBEB;
        border-left: 5px solid #F59E0B;
        color: #92400E;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 16px;
        font-weight: 500;
    }
    
    .rbac-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: #E0E7FF;
        color: #4338CA;
    }
    
    .telemetry-footer {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        background: #0F172A;
        color: #94A3B8;
        font-size: 0.78rem;
        padding: 8px 24px;
        border-top: 1px solid #334155;
        z-index: 999;
        display: flex;
        justify-content: space-between;
    }
    </style>
    """
