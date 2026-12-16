"""SIMULATED data for teaching (N = 1,200). Not real patients. All probabilities are assumptions.
Black British and White British are sampled 600:600 on purpose; this is NOT the population ratio."""
import numpy as np, pandas as pd
import streamlit as st
from scipy.stats import chi2

rng = np.random.default_rng(2026)
rows = []
p_q1 = {"White_British": .60, "Black_British": .75}
up = {("White_British",1):.625, ("White_British",5):.765, ("Black_British",1):.54, ("Black_British",5):.68}
base = {("White_British",1):.390, ("White_British",5):.263, ("Black_British",1):.500, ("Black_British",5):.250}   # ASSUMED interaction: RR 1.48 vs 2.00
F_AGE = {"25-49":.88, "50-64":1.30}; mean_age = .65*.88 + .35*1.30
F_SCR = {"Up_to_date":1.0, "Overdue":1.95}

for eth in ["White_British", "Black_British"]:
    for _ in range(600):
        q = 1 if rng.random() < p_q1[eth] else 5
        age = "25-49" if rng.random() < .65 else "50-64"
        sub = "Not_applicable"
        if eth == "Black_British":
            sub = "African" if rng.random() < .70 else "Caribbean"
        pu = up[(eth,q)]
        scr = "Up_to_date" if rng.random() < pu else "Overdue"
        risk = base[(eth,q)] * F_AGE[age]/mean_age * F_SCR[scr]/(pu + (1-pu)*1.95)
        rows.append([age, q, eth, sub, scr, int(rng.random() < risk)])

df = pd.DataFrame(rows, columns=["Age_Group","IMD_Quintile","Ethnicity","Black_Subgroup","Screening_Status","Late_Stage"])
df = df.sample(frac=1, random_state=2026).reset_index(drop=True)
df.insert(0, "ID", [f"SIM{i:04d}" for i in range(1, len(df)+1)])

Z = 1.959964
def cells(d):
    e, c = d[d.IMD_Quintile==1], d[d.IMD_Quintile==5]
    a, cc = int(e.Late_Stage.sum()), int(c.Late_Stage.sum())
    return a, len(e)-a, cc, len(c)-cc
def stats(a,b,c,d):
    n1, n0 = a+b, c+d
    rr = (a/n1)/(c/n0); se = np.sqrt(1/a - 1/n1 + 1/c - 1/n0)
    return rr, rr*np.exp(-Z*se), rr*np.exp(Z*se), se
def show(label, d):
    a,b,c,dd = cells(d); rr,lo,hi,_ = stats(a,b,c,dd)
    return {
        "Analysis": label,
        "Q1 late-stage / total": f"{a}/{a+b}",
        "Q1 rate": a/(a+b),
        "Q5 late-stage / total": f"{c}/{c+dd}",
        "Q5 rate": c/(c+dd),
        "Risk ratio (95% CI)": f"{rr:.2f} ({lo:.2f}–{hi:.2f})",
        "Odds ratio": a*dd/(b*c),
    }
def pooled(strata, label):
    num=den=v=0; logs=[]; w=[]
    for d in strata:
        a,b,c,dd = cells(d); n1,n0 = a+b,c+dd; n=n1+n0
        num += a*n0/n; den += c*n1/n; v += (n1*n0*(a+c) - a*c*n)/n**2
        rr,_,_,se = stats(a,b,c,dd); logs.append(np.log(rr)); w.append(se**-2)
    mh=num/den; se=np.sqrt(v/(num*den)); logs,w=np.array(logs),np.array(w)
    Q=(w*(logs-(w*logs).sum()/w.sum())**2).sum(); k=len(w)-1
    return {
        "Analysis": label,
        "Mantel–Haenszel RR (95% CI)": f"{mh:.2f} ({mh*np.exp(-Z*se):.2f}–{mh*np.exp(Z*se):.2f})",
        "Heterogeneity Q": f"{Q:.2f}",
        "df": k,
        "Heterogeneity p-value": f"{chi2.sf(Q,k):.2f}",
    }

def format_subgroup_line(label, d):
    a, b, c, dd = cells(d)
    rr, lo, hi, _ = stats(a, b, c, dd)
    return (
        f"{label:32s} Q1 {a}/{a+b} ({a/(a+b):.1%})  "
        f"Q5 {c}/{c+dd} ({c/(c+dd):.1%})  "
        f"RR {rr:.2f} ({lo:.2f}-{hi:.2f})  OR {a*dd/(b*c):.2f}"
    )

def format_pooled_line(strata, label):
    result = pooled(strata, label)
    return (
        f"{label}: RR_MH {result['Mantel–Haenszel RR (95% CI)']}; "
        f"Q={result['Heterogeneity Q']}, df={result['df']}, "
        f"p={result['Heterogeneity p-value']}"
    )

st.set_page_config(page_title="Screening equity simulator", page_icon="📊", layout="wide")
st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(180deg, #f3f7fb 0%, #ffffff 360px); }
        .block-container { max-width: 1220px; padding-top: 2rem; padding-bottom: 3rem; }
        h1, h2, h3 { color: #12243a; letter-spacing: -0.025em; }
        [data-testid="stMetric"] {
                background: #ffffff; border: 1px solid #dce6f0; border-radius: 16px;
                padding: 18px 20px; box-shadow: 0 5px 18px rgba(27, 55, 87, 0.06);
        }
        [data-testid="stMetricLabel"] { color: #53677d; }
        [data-testid="stMetricValue"] { color: #15395b; }
        .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #dce6f0; }
        .stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 10px 16px; }
        .stDownloadButton button { border-radius: 10px; font-weight: 600; }
        [data-testid="stDataFrame"] { border: 1px solid #e1e9f1; border-radius: 12px; overflow: hidden; }
        </style>
        <div style="background:linear-gradient(115deg,#102b46,#176b78);padding:30px 34px;
                                border-radius:20px;margin:0 0 22px;color:white;">
            <div style="font-size:12px;letter-spacing:.16em;text-transform:uppercase;
                                    color:#a9e3df;font-weight:700;">Interactive teaching tool · synthetic data</div>
            <div style="font-size:38px;line-height:1.15;font-weight:750;margin-top:8px;">
                Screening equity simulator
            </div>
            <div style="font-size:16px;color:#e3eff4;margin-top:9px;">
                Explore how assumed factors shape simulated late-stage outcomes.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
)
st.warning(
    "SIMULATED teaching data only (N = 1,200). These are not real patients. "
    "All probabilities are assumptions. White British and Black British groups "
    "are sampled 600:600 on purpose; this is not the population ratio."
)
st.caption("The fixed random seed makes this example reproducible. Results describe this simulated dataset only.")

overview, analyses, data_tab, report_tab = st.tabs(
    ["Overview", "Analyses", "Simulated data", "Original-style report"]
)

with overview:
    col1, col2, col3 = st.columns(3)
    col1.metric("Simulated records", f"{len(df):,}")
    col2.metric("White British records", int((df.Ethnicity == "White_British").sum()))
    col3.metric("Black British records", int((df.Ethnicity == "Black_British").sum()))
    st.subheader("Late-stage outcome by ethnicity")
    ethnicity_summary = (
        df.groupby("Ethnicity")["Late_Stage"]
        .agg(Cases="sum", Total="count", Proportion="mean")
        .reset_index()
    )
    st.dataframe(ethnicity_summary, hide_index=True, use_container_width=True)
    quintile_chart = (
        df.groupby(["IMD_Quintile", "Ethnicity"])["Late_Stage"]
        .mean()
        .unstack("Ethnicity")
    )
    quintile_chart.index = [f"Q{quintile}" for quintile in quintile_chart.index]
    st.subheader("Compare simulated outcome proportions")
    st.bar_chart(quintile_chart, y_label="Proportion late-stage", x_label="IMD quintile")
    st.caption("Proportions and comparisons are based on simulated observations and should not be interpreted as clinical evidence.")

with analyses:
    analysis_rows = [show("Crude", df)]
    ethnicities = list(p_q1)
    age_groups = list(F_AGE)
    for ethnicity in ethnicities:
        analysis_rows.append(show(ethnicity.replace("_", " "), df[df.Ethnicity == ethnicity]))
    for ethnicity in ethnicities:
        for age_group in age_groups:
            subset = df[(df.Ethnicity == ethnicity) & (df.Age_Group == age_group)]
            analysis_rows.append(show(f"{ethnicity.replace('_', ' ')}; age {age_group}", subset))
    analysis_rows.append(show("Black African only", df[df.Black_Subgroup == "African"]))
    st.subheader("Risk ratios by subgroup")
    st.dataframe(pd.DataFrame(analysis_rows), hide_index=True, use_container_width=True)

    pooled_rows = [
        pooled([df[df.Ethnicity == ethnicity] for ethnicity in ethnicities], "Stratified by ethnicity"),
        pooled([
            df[(df.Ethnicity == ethnicity) & (df.Age_Group == age_group)]
            for ethnicity in ethnicities for age_group in age_groups
        ], "Stratified by ethnicity and age"),
    ]
    st.subheader("Pooled estimates and heterogeneity")
    st.dataframe(pd.DataFrame(pooled_rows), hide_index=True, use_container_width=True)
    st.caption("Risk ratios compare the simulated late-stage proportions for IMD quintile 1 versus quintile 5. Pooled estimates use the Mantel–Haenszel method.")

    st.subheader("Late-stage outcomes by ethnicity and screening status")
    screening_summary = (
        df.groupby(["Ethnicity", "Screening_Status"])["Late_Stage"]
        .agg(Cases="sum", Total="count", Proportion="mean")
        .reset_index()
    )
    st.dataframe(screening_summary, hide_index=True, use_container_width=True)

with data_tab:
    st.subheader("Preview")
    st.dataframe(df.head(25), hide_index=True, use_container_width=True)
    st.download_button(
        "Download all simulated records (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="section3_interaction_all_SIMULATED.csv",
        mime="text/csv",
    )
    download_columns = st.columns(len(p_q1))
    for column, ethnicity in zip(download_columns, p_q1):
        group_df = df[df.Ethnicity == ethnicity]
        column.download_button(
            f"Download {ethnicity.replace('_', ' ')} CSV",
            data=group_df.to_csv(index=False).encode("utf-8"),
            file_name=f"section3_interaction_{ethnicity.lower()}_SIMULATED.csv",
            mime="text/csv",
            key=f"download_{ethnicity}",
        )

with report_tab:
    ethnicities = list(p_q1)
    age_groups = list(F_AGE)
    report_lines = [format_subgroup_line("Crude", df)]
    for ethnicity in ethnicities:
        report_lines.append(format_subgroup_line(ethnicity, df[df.Ethnicity == ethnicity]))
    for ethnicity in ethnicities:
        for age_group in age_groups:
            subset = df[(df.Ethnicity == ethnicity) & (df.Age_Group == age_group)]
            report_lines.append(format_subgroup_line(f"{ethnicity} {age_group}", subset))
    report_lines.append(
        format_pooled_line(
            [df[df.Ethnicity == ethnicity] for ethnicity in ethnicities],
            "By ethnicity",
        )
    )
    report_lines.append(
        format_pooled_line(
            [
                df[(df.Ethnicity == ethnicity) & (df.Age_Group == age_group)]
                for ethnicity in ethnicities for age_group in age_groups
            ],
            "By ethnicity x age",
        )
    )
    report_lines.append(
        format_subgroup_line("Black African only", df[df.Black_Subgroup == "African"])
    )
    report_lines.append("")
    report_lines.append(df.groupby("Ethnicity").Late_Stage.agg(["sum", "count", "mean"]).to_string())
    report_lines.append("")
    report_lines.append(
        df.groupby(["Ethnicity", "Screening_Status"])
        .Late_Stage.agg(["sum", "count", "mean"])
        .to_string()
    )
    st.text("\n".join(report_lines))

