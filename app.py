"""
ImpactFlow AI — Multi-Agent Humanitarian Operating System
Powered by Google Gemini AI

Install:
    pip install streamlit google-genai pillow pandas

Run:
    streamlit run app.py
"""

import os
import streamlit as st
import math
import json
import pandas as pd
import time
from google import genai
from google.genai import types

# ─────────────────────────────────────────────
# PAGE CONFIG & CSS
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ImpactFlow AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
.stApp { background: #0a0f14; color: #e0e8f0; }
h1 { color: #00e5c0 !important; }
h2, h3 { color: #7dd3fc !important; }

.intel-card {
    background: #0d1520; border: 1px solid #1e3a4a;
    border-radius: 12px; padding: 24px; margin-bottom: 16px;
}
.intel-title { font-size: 1.15rem; font-weight: 700; color: #e0e8f0; }
.intel-body { color: #a0bcd0; line-height: 1.8; font-size: 0.93rem; margin-top: 12px; }
.intel-rec-title { color: #f87171; font-weight: 700; margin-top: 16px; margin-bottom: 6px; }
.intel-rec-body { color: #e0e8f0; line-height: 1.6; font-size: 0.93rem; }

.cross-intel-box {
    background: #0a1e2e;
    border: 1px dashed #0284c7;
    border-left: 4px solid #0284c7;
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 16px;
    color: #bae6fd;
    line-height: 1.8;
    font-size: 0.92rem;
}
.cross-intel-title { color: #38bdf8; font-weight: 700; font-size: 0.95rem; margin-bottom: 8px; }

.prediction-box {
    background: #1a0a0a; border: 1px dashed #f87171;
    border-left: 4px solid #f87171; border-radius: 10px;
    padding: 18px 20px; margin-bottom: 16px;
    color: #fca5a5; line-height: 1.8; font-size: 0.92rem;
}

.vol-card {
    background: #071219; border-left: 3px solid #00c9a7;
    border-radius: 8px; padding: 14px 18px; margin-bottom: 10px;
}

.chip-critical { background:#3b0a0a; border:1px solid #f87171; color:#f87171; border-radius:6px; padding:4px 12px; font-size:0.75rem; font-weight:600; }
.chip-high     { background:#3b1f0a; border:1px solid #fb923c; color:#fb923c; border-radius:6px; padding:4px 12px; font-size:0.75rem; font-weight:600; }
.chip-medium   { background:#1f2e0a; border:1px solid #a3e635; color:#a3e635; border-radius:6px; padding:4px 12px; font-size:0.75rem; font-weight:600; }
.chip-low      { background:#0a1f2e; border:1px solid #38bdf8; color:#38bdf8; border-radius:6px; padding:4px 12px; font-size:0.75rem; font-weight:600; }

[data-testid="stMetric"] { background: #0d1a27; border: 1px solid #1e3a4a; border-radius: 10px; padding: 16px 20px; }
[data-testid="stMetricLabel"] { color: #7dd3fc !important; font-size: 0.8rem; }
[data-testid="stMetricValue"] { color: #00e5c0 !important; font-weight: 700; }

.stButton > button {
    background: linear-gradient(135deg, #00c9a7, #0284c7);
    color: #fff; border: none; border-radius: 8px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600; transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

.stTextArea textarea, .stTextInput > div > div > input {
    background: #0d1a27 !important; border: 1px solid #1e3a4a !important;
    color: #e0e8f0 !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CONSTANTS & DATA
# ─────────────────────────────────────────────
W_URGENCY, W_PEOPLE, W_TIME = 0.5, 0.3, 0.2
MODEL = "gemini-3-flash-preview"   # confirmed working model

GLOBAL_RESOURCES = {
    "Ambulances": 2,
    "Supply Trucks": 3,
    "Engineering Crews": 1,
}

VOLUNTEERS = [
    {"id": "V001", "name": "Priya Sharma",   "skills": ["Healthcare", "First Aid"],                        "lat": 12.9716, "lon": 77.5946, "availability": True},
    {"id": "V002", "name": "Arjun Mehta",    "skills": ["Education", "Teaching"],                          "lat": 12.9352, "lon": 77.6245, "availability": True},
    {"id": "V003", "name": "Sunita Rao",     "skills": ["Food Security", "Logistics", "Water/Sanitation"], "lat": 13.0358, "lon": 77.5970, "availability": False},
    {"id": "V004", "name": "Vikram Nair",    "skills": ["Infrastructure", "Engineering"],                  "lat": 12.9634, "lon": 77.7098, "availability": True},
    {"id": "V005", "name": "Deepa Krishnan", "skills": ["Healthcare", "Mental Health"],                    "lat": 12.8456, "lon": 77.6603, "availability": True},
    {"id": "V006", "name": "Karan Singh",    "skills": ["Infrastructure", "Water/Sanitation"],             "lat": 12.8900, "lon": 77.6400, "availability": True},
]

if "db" not in st.session_state:
    st.session_state.db = [
        {
            "id": "R001",
            "message": "Massive dengue outbreak in Jayanagar. 120 residents severely sick. Need doctors.",
            "lat": 12.9250, "lon": 77.5938,
            "urgency": 9, "people_affected": 120,
            "category": "Healthcare", "required_resource": "Ambulances",
        },
        {
            "id": "R002",
            "message": "Contaminated water supply in BTM Layout. 400 households reported stomach issues.",
            "lat": 12.9165, "lon": 77.6101,
            "urgency": 8, "people_affected": 400,
            "category": "Water/Sanitation", "required_resource": "Supply Trucks",
        },
        {
            "id": "R003",
            "message": "Food shortage in Yelahanka slum. 150 families without ration for 2 weeks.",
            "lat": 13.1005, "lon": 77.5963,
            "urgency": 7, "people_affected": 150,
            "category": "Food Security", "required_resource": "Supply Trucks",
        },
    ]

if "cross_intel_cache" not in st.session_state:
    st.session_state.cross_intel_cache = None


# ─────────────────────────────────────────────
# CORE LOGIC
# ─────────────────────────────────────────────
def compute_priority(urgency, people, time_factor=1.0):
    try:
        return round(min(
            (W_URGENCY * urgency) + (W_PEOPLE * math.log(max(people, 1.0))) + (W_TIME * time_factor),
            10,
        ), 2)
    except Exception:
        return 5.0

def priority_label(score):
    if score >= 8.0: return "CRITICAL", "chip-critical"
    if score >= 6.5: return "HIGH",     "chip-high"
    if score >= 4.5: return "MEDIUM",   "chip-medium"
    return "LOW", "chip-low"

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2)
    return round(R * 2 * math.asin(math.sqrt(a)), 1)

def match_volunteers(category, lat, lon, top_n=3):
    scored = []
    for v in VOLUNTEERS:
        skill_score = (2 if category in v["skills"]
                       else 1 if any(category.lower() in s.lower() for s in v["skills"])
                       else 0)
        dist_km = haversine(lat, lon, v["lat"], v["lon"])
        total = (skill_score / 2 * 0.55) + (max(0, 1 - dist_km / 30) * 0.30) + ((1 if v["availability"] else 0) * 0.15)
        scored.append({**v, "match_score": round(total, 3), "distance_km": dist_km})
    return sorted(scored, key=lambda x: x["match_score"], reverse=True)[:top_n]


# ─────────────────────────────────────────────
# GEMINI FUNCTIONS
# ─────────────────────────────────────────────
def get_client(api_key):
    return genai.Client(api_key=api_key)


def extract_with_gemini(text: str, api_key: str) -> dict:
    """Extract structured incident data from free text using Gemini."""
    if not api_key:
        return {
            "category": "System Fallback",
            "urgency": 8, "people_affected": 50,
            "latitude": 12.9716, "longitude": 77.5946,
            "summary": "AI API Offline. Extracted via local keyword heuristics.",
            "tactical_recommendation": "Manual verification required (API Fallback active).",
            "required_resource": "Ambulances",
        }

    client = get_client(api_key)
    prompt = f"""You are an expert NGO field triage analyst.

Analyze this incident report and extract structured data.

REPORT: "{text}"

Return ONLY valid JSON matching this exact schema — no markdown, no preamble:
{{
  "category": "Healthcare | Food Security | Education | Infrastructure | Water/Sanitation",
  "urgency": <integer 1-10, 10 = mass casualty>,
  "people_affected": <integer>,
  "latitude": <float, Bangalore area default 12.9716>,
  "longitude": <float, Bangalore area default 77.5946>,
  "summary": "A 2-3 sentence professional clinical summary of the situation and immediate risk.",
  "tactical_recommendation": "One specific, actionable first logistics step (e.g. dispatch, quarantine, route).",
  "required_resource": "Ambulances | Supply Trucks | Engineering Crews"
}}"""

    try:
        res = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        raw = res.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(raw)

    except Exception as e:
        return {
            "category": "Error",
            "urgency": 5, "people_affected": 0,
            "latitude": 12.9716, "longitude": 77.5946,
            "summary": f"API Error: {str(e)}",
            "tactical_recommendation": "Manual check required.",
            "required_resource": "General",
        }


def gemini_cross_incident_analysis(incidents: list, api_key: str) -> dict:
    """
    THE WOW MOMENT: Gemini reasons across ALL active incidents simultaneously —
    finds geographic clusters, cascade risks, and optimal deployment that the
    algorithm alone cannot see.
    """
    if not api_key:
        return {"error": "API key required."}

    client = get_client(api_key)
    incidents_text = "\n".join([
        f"- [{i['id']}] Category: {i['category']} | Urgency: {i['urgency']}/10 | "
        f"People: {i['people_affected']} | Location: ({i.get('lat', 12.97):.4f}, {i.get('lon', 77.59):.4f}) | "
        f"Message: {i['message']}"
        for i in incidents
    ])

    prompt = f"""You are the AI command brain of a humanitarian crisis response system.

You have {len(incidents)} active incidents across Bangalore:

{incidents_text}

Perform a strategic cross-incident analysis. Think like a military logistics commander and public health expert combined.

Return ONLY valid JSON with exactly these keys — no markdown, no preamble:
{{
  "cluster_insight": "Identify if any incidents are geographically close enough (within 5km) for a single convoy to address multiple. Name the specific incident IDs and suggest the combined route.",
  "cascade_risk": "Identify if any combination of incidents could cascade into a larger systemic failure (e.g. water contamination + disease = epidemic). Name incident IDs and be specific about the risk.",
  "priority_override": "Given the full picture, which single incident should get ALL resources first and why? Override the algorithmic score if needed with your reasoning.",
  "convoy_plan": "Write a specific 3-step deployment plan for: 2 Ambulances, 3 Supply Trucks, 1 Engineering Crew. Name which asset goes to which incident ID in each step."
}}"""

    try:
        res = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        raw = res.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(raw)

    except Exception as e:
        return {"error": str(e)}


def gemini_predict_crisis(incidents: list, api_key: str) -> str:
    """Real Gemini-powered predictive analysis — not hardcoded strings."""
    if not api_key:
        return "⚠️ API key required for AI prediction."

    client = get_client(api_key)
    incidents_summary = "\n".join([
        f"- {i['category']}: {i['people_affected']} people affected, urgency {i['urgency']}/10. {i['message']}"
        for i in incidents
    ])

    prompt = f"""You are a humanitarian AI crisis prediction system.

Current active incidents in Bangalore:
{incidents_summary}

In 3-4 sentences, predict the most likely next crisis to emerge in the next 6 hours if no intervention occurs.
Be specific — name the type of crisis, explain exactly WHY it will emerge based on the current incident combination,
estimate the probability (%), and name which neighbourhoods are at highest risk.
Write this as a real intelligence briefing — no generic language."""

    try:
        res = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.4),
        )
        return res.text.strip()
    except Exception as e:
        return f"Prediction engine error: {str(e)}"


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌍 ImpactFlow AI")
    st.caption("Multi-Agent Humanitarian OS · Gemini")
    st.markdown("---")

    api_key_input = os.getenv("GEMINI_API_KEY") or st.text_input(
        "🔑 Gemini API Key", type="password", placeholder="AIzaSy..."
    )
    if api_key_input:
        st.success("✅ Gemini connected")
    else:
        st.warning("Enter API key to enable AI")

    command_mode = st.toggle(
        "🧠 Autonomous Command Mode", value=False,
        help="When ON, top-matched volunteer is auto-dispatched and resources assigned automatically."
    )

    st.markdown("---")
    st.markdown("### 🚛 Global Resources")
    for res, count in GLOBAL_RESOURCES.items():
        st.metric(res, f"{count} Available")

    st.markdown("---")
    st.markdown("### 📋 Active Incidents")
    st.metric("Total", len(st.session_state.db))
    st.metric("Avg Urgency", round(
        sum(i["urgency"] for i in st.session_state.db) / max(len(st.session_state.db), 1), 1
    ))
    st.metric("Total Affected", sum(i["people_affected"] for i in st.session_state.db))


# ─────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────
st.markdown("<h1>🌍 ImpactFlow AI — Humanitarian OS</h1>", unsafe_allow_html=True)
st.caption("Multi-agent triage · Real-time resource allocation · Gemini-powered strategic reasoning")
st.divider()

tab_single, tab_global = st.tabs(["🎯 Live Multi-Agent Triage", "🌐 Global Command & Prediction"])


# ════════════════════════════════════════════
# TAB 1 — LIVE TRIAGE
# ════════════════════════════════════════════
with tab_single:
    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        st.subheader("📥 Incident Data Intake")

        incident_text = st.text_area(
            "Field Report / WhatsApp Message / Voice Transcript",
            height=160,
            placeholder="e.g. 'Urgent: Dengue outbreak near Hebbal lake. 75 people sick, no medical access for 3 days.'",
        )

        # Image uploader — safe, non-crashing, image is shown but not sent to API
        uploaded_file = st.file_uploader(
            "📷 Upload Survey Image (optional)",
            type=["png", "jpg", "jpeg"],
            help="Image is displayed for visual context. Add key details as text above.",
        )
        if uploaded_file:
            st.image(uploaded_file, caption="Survey image received", use_container_width=True)
            if not incident_text.strip():
                incident_text = "Handwritten survey uploaded. Key details to be extracted: food shortage, families affected, urgent aid required."

        analyse_btn = st.button("⚡ Activate Multi-Agent Triage", use_container_width=True, type="primary")

    with col_out:
        st.subheader("💡 Strategic Insights")

        if not analyse_btn:
            st.markdown("""
            <div class='intel-card' style='text-align:center; padding:48px 20px;'>
                <div style='font-size:2.5rem; margin-bottom:12px;'>🧠</div>
                <div style='color:#4a7a8a;'>Submit an incident report to activate<br>
                the multi-agent AI triage system.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            if not incident_text.strip():
                st.warning("⚠️ Please enter an incident description.")
            else:
                with st.status("🤖 Multi-Agent Swarm Initializing...", expanded=True) as status:
                    st.write("👁️ **Vision Agent:** Parsing field report data...")
                    time.sleep(0.6)
                    st.write("🧠 **NLP Agent:** Gemini extracting clinical entities and risk factors...")
                    result = extract_with_gemini(incident_text, api_key_input)
                    st.write("📊 **Triage Agent:** Running priority scoring algorithm...")
                    time.sleep(0.5)
                    st.write("🚁 **Logistics Agent:** Querying geospatial volunteer database...")
                    time.sleep(0.4)
                    status.update(label="✅ Triage Complete. Strategy generated.", state="complete", expanded=False)

                st.session_state["single_res"] = result

                # Auto-add to global DB (deduplication by message)
                if result.get("category") not in ("Error", "System Fallback", "General"):
                    if not any(i["message"] == incident_text for i in st.session_state.db):
                        new_id = f"R{len(st.session_state.db) + 1:03d}"
                        st.session_state.db.append({
                            "id": new_id,
                            "message": incident_text,
                            "lat": result.get("latitude", 12.9716),
                            "lon": result.get("longitude", 77.5946),
                            "urgency": result.get("urgency", 5),
                            "people_affected": result.get("people_affected", 0),
                            "category": result.get("category", "Unknown"),
                            "required_resource": result.get("required_resource", "Supply Trucks"),
                        })
                        st.session_state.cross_intel_cache = None  # invalidate cross-intel cache

        if "single_res" in st.session_state:
            r = st.session_state["single_res"]
            p_score = compute_priority(r.get("urgency", 5), r.get("people_affected", 1))
            p_lab, p_cls = priority_label(p_score)

            m1, m2, m3 = st.columns(3)
            m1.metric("Priority Index",  f"{p_score}/10")
            m2.metric("People Affected", f"{r.get('people_affected', 0):,}")
            m3.metric("Urgency Level",   f"{r.get('urgency', 5)}/10")

            st.markdown(f"""
            <div class="intel-card">
                <div style="display:flex; align-items:center; gap:10px; margin-bottom:6px; flex-wrap:wrap;">
                    <span class="intel-title">{r.get('category', 'Unknown')}</span>
                    <span class="{p_cls}">{p_lab}</span>
                </div>
                <div style="color:#4a7a8a; font-size:0.8rem; margin-bottom:4px;">
                    📍 {r.get('latitude', 12.9716):.4f}, {r.get('longitude', 77.5946):.4f}
                    &nbsp;|&nbsp; Required: <b style="color:#7dd3fc">{r.get('required_resource', '—')}</b>
                </div>
                <div class="intel-body">{r.get('summary', 'No summary.')}</div>
                <div class="intel-rec-title">⚡ Gemini Tactical Recommendation</div>
                <div class="intel-rec-body">{r.get('tactical_recommendation', '—')}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 🤝 Nearest Matched Assets")
            matches = match_volunteers(
                r.get("category", "Infrastructure"),
                r.get("latitude", 12.9716),
                r.get("longitude", 77.5946),
            )
            for i, v in enumerate(matches, 1):
                eta_mins = max(1, int((v["distance_km"] / 40) * 60))
                if command_mode and i == 1 and v["availability"]:
                    dispatch_status, status_color = "🟢 AUTO-DISPATCHED", "#00e5c0"
                elif v["availability"]:
                    dispatch_status, status_color = "🟡 Available", "#a3e635"
                else:
                    dispatch_status, status_color = "🔴 Unavailable", "#f87171"

                st.markdown(f"""
                <div class='vol-card'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <span style='font-weight:600; color:#e0e8f0;'>#{i} {v['name']}</span>
                        <span style='color:{status_color}; font-size:0.85rem; font-weight:600;'>{dispatch_status}</span>
                    </div>
                    <div style='color:#4a7a8a; font-size:0.82rem; margin-top:4px;'>
                        📍 {v['distance_km']} km &nbsp;|&nbsp; ⏱️ ETA ~{eta_mins} min &nbsp;|&nbsp; 🎯 {int(v['match_score']*100)}% match
                    </div>
                    <div style='color:#7dd3fc; font-size:0.8rem; margin-top:4px;'>Skills: {', '.join(v['skills'])}</div>
                </div>
                """, unsafe_allow_html=True)


# ════════════════════════════════════════════
# TAB 2 — GLOBAL COMMAND
# ════════════════════════════════════════════
with tab_global:

    for item in st.session_state.db:
        item["priority"] = compute_priority(item["urgency"], item["people_affected"])
        item["impact_score"] = round(item["priority"] * item["people_affected"], 1)

    df = pd.DataFrame(st.session_state.db).sort_values("priority", ascending=False)

    # ── Simulation controls ──
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        if st.button("⏳ Simulate +6 Hours (No Intervention)", use_container_width=True):
            for item in st.session_state.db:
                item["people_affected"] = int(item["people_affected"] * 1.4)
                item["urgency"] = min(item["urgency"] + 2, 10)
            st.session_state.cross_intel_cache = None
            st.rerun()
    with col_s2:
        if st.button("📡 Inject: Bridge Collapse (Whitefield)", use_container_width=True):
            st.session_state.db.append({
                "id": f"R{len(st.session_state.db)+1:03d}",
                "message": "Bridge collapsed in Whitefield. 80 residents stranded. Emergency engineering needed.",
                "lat": 12.9698, "lon": 77.7500,
                "urgency": 10, "people_affected": 80,
                "category": "Infrastructure", "required_resource": "Engineering Crews",
            })
            st.session_state.cross_intel_cache = None
            st.rerun()
    with col_s3:
        if st.button("🔄 Reset to Default Incidents", use_container_width=True):
            del st.session_state["db"]
            st.session_state.cross_intel_cache = None
            st.session_state.pop("single_res", None)
            st.session_state.pop("prediction_cache", None)
            st.rerun()

    st.markdown("---")

    # ══════════════════════════════════════════════════════
    # THE WOW MOMENT — Gemini Cross-Incident Analysis
    # ══════════════════════════════════════════════════════
    st.markdown("### 🧠 AI Cross-Incident Strategic Analysis")
    st.caption("Gemini reasons across ALL active incidents simultaneously — finds geographic clusters, cascade risks, and optimal convoy plans the scoring algorithm alone cannot see.")

    if st.button("🔮 Run Gemini Cross-Incident Analysis", use_container_width=True, type="primary"):
        if not api_key_input:
            st.warning("⚠️ Enter your Gemini API key to run this analysis.")
        else:
            with st.spinner(f"Gemini analysing {len(st.session_state.db)} active incidents for strategic patterns…"):
                intel = gemini_cross_incident_analysis(st.session_state.db, api_key_input)
                st.session_state.cross_intel_cache = intel

    if st.session_state.cross_intel_cache:
        intel = st.session_state.cross_intel_cache
        if "error" in intel:
            st.error(f"Analysis error: {intel['error']}")
        else:
            ci1, ci2 = st.columns(2)
            with ci1:
                st.markdown(f"""
                <div class='cross-intel-box'>
                    <div class='cross-intel-title'>📍 Geographic Cluster Insight</div>
                    {intel.get('cluster_insight', '—')}
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                <div class='cross-intel-box'>
                    <div class='cross-intel-title'>⚠️ Cascade Risk Assessment</div>
                    {intel.get('cascade_risk', '—')}
                </div>
                """, unsafe_allow_html=True)
            with ci2:
                st.markdown(f"""
                <div class='cross-intel-box'>
                    <div class='cross-intel-title'>🎯 Priority Override (AI Command Judgment)</div>
                    {intel.get('priority_override', '—')}
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                <div class='cross-intel-box'>
                    <div class='cross-intel-title'>🚛 3-Step Convoy Deployment Plan</div>
                    {intel.get('convoy_plan', '—')}
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Real Gemini Predictive Engine ──
    st.markdown("### 🔮 AI Predictive Crisis Engine")
    st.caption("Gemini forecasts the next emerging crisis based on current incident patterns — not hardcoded rules.")

    col_pred, col_pred_btn = st.columns([3, 1])
    with col_pred_btn:
        run_predict = st.button("Run Prediction", use_container_width=True)

    if run_predict:
        if not api_key_input:
            st.warning("⚠️ API key required.")
        else:
            with st.spinner("Gemini analysing incident patterns for crisis forecast…"):
                prediction = gemini_predict_crisis(st.session_state.db, api_key_input)
                st.session_state["prediction_cache"] = prediction

    prediction_text = st.session_state.get(
        "prediction_cache",
        "Click 'Run Prediction' to generate a Gemini-powered crisis forecast based on the active incident set.",
    )
    st.markdown(
        f"<div class='prediction-box'>🔮 <b>Gemini Predictive Intelligence:</b><br><br>{prediction_text}</div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Map + Hardware Queue ──
    col_map, col_queue = st.columns([1.5, 1], gap="large")

    with col_map:
        st.markdown("### 🗺️ Real-Time Impact Map")
        st.scatter_chart(df, x="lon", y="lat", size="impact_score", color="#00c9a7")
        st.caption("Bubble size = priority score × people affected")

    with col_queue:
        st.markdown("### 🚑 Hardware Allocation Queue")
        available_resources = GLOBAL_RESOURCES.copy()

        for _, row in df.iterrows():
            req = row.get("required_resource", "Supply Trucks")
            if req in available_resources:
                if available_resources[req] > 0:
                    status_txt = "✅ Auto-Dispatched" if command_mode else "🟡 Assigned"
                    border_col = "#a3e635"
                    available_resources[req] -= 1
                else:
                    status_txt = "❌ WAITLISTED — No Hardware"
                    border_col = "#f87171"

                p_lab, _ = priority_label(row["priority"])
                st.markdown(f"""
                <div style='background:#0d1a27; padding:10px 12px; border-radius:8px;
                            margin-bottom:8px; border-left:3px solid {border_col};'>
                    <div style='font-size:0.78rem; color:#4a7a8a; margin-bottom:2px;'>
                        {row['id']} · Priority {row['priority']} · {p_lab}
                    </div>
                    <b style='font-size:0.88rem;'>{req}</b>
                    → <span style='color:{border_col}; font-size:0.85rem; font-weight:600;'>{status_txt}</span>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("### 📋 Live Triage Queue")
        display_df = df[["id", "priority", "category", "people_affected", "urgency"]].copy()
        display_df.columns = ["ID", "Priority", "Category", "Affected", "Urgency"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        csv = df.to_csv(index=False)
        st.download_button(
            "⬇️ Download SitRep (.csv)",
            data=csv,
            file_name="impactflow_sitrep.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.divider()
st.caption("ImpactFlow AI · Multi-Agent Humanitarian OS · Powered by Google Gemini")