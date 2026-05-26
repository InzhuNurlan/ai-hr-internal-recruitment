import streamlit as st
import streamlit.components.v1 as components
import pdfplumber
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go
import gspread
from google.oauth2.service_account import Credentials
from datetime import datetime
import re, os
import numpy as np

st.set_page_config(page_title="AI Internal Mobility", page_icon="⬡", layout="wide")

# Глобальные стили — только для нативных элементов Streamlit
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=JetBrains+Mono:wght@300;400&display=swap');
html,body,[class*="css"],.stApp{font-family:'Syne',sans-serif!important;background:#0A0A0F!important;color:#F0EFF8!important;}
#MainMenu,footer,header{visibility:hidden;}
[data-testid="stSidebar"]{background:#111118!important;border-right:1px solid #2A2A38!important;}
.stTabs [data-baseweb="tab-list"]{background:transparent!important;border-bottom:1px solid #2A2A38!important;}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:#8B8AA0!important;font-family:'Syne',sans-serif!important;font-size:13px!important;font-weight:500!important;padding:10px 20px!important;border-bottom:2px solid transparent!important;border-radius:0!important;}
.stTabs [aria-selected="true"]{color:#F0EFF8!important;border-bottom:2px solid #6C63FF!important;background:transparent!important;}
.stButton>button{background:transparent!important;border:1px solid #3A3A50!important;color:#F0EFF8!important;font-family:'Syne',sans-serif!important;border-radius:8px!important;}
.stButton>button:hover{border-color:#6C63FF!important;color:#9D97FF!important;}
[data-testid="stDownloadButton"]>button{background:#6C63FF!important;border:none!important;color:white!important;border-radius:8px!important;}
[data-testid="stFileUploader"]{background:#18181F!important;border:1px dashed #3A3A50!important;border-radius:12px!important;}
.stProgress>div>div>div>div{background:#6C63FF!important;}
.stTextInput input{background:#18181F!important;border:1px solid #2A2A38!important;color:#F0EFF8!important;border-radius:8px!important;}
[data-testid="stSlider"]>div>div>div{background:#6C63FF!important;}
hr{border-color:#2A2A38!important;}
[data-testid="stCheckbox"] label{color:#8B8AA0!important;font-size:13px!important;}
.streamlit-expanderHeader{background:#18181F!important;border:1px solid #2A2A38!important;border-radius:8px!important;color:#8B8AA0!important;}
.streamlit-expanderContent{background:#111118!important;border:1px solid #2A2A38!important;}
::-webkit-scrollbar{width:4px;} ::-webkit-scrollbar-thumb{background:#3A3A50;border-radius:2px;}
iframe{border:none!important;}
</style>
""", unsafe_allow_html=True)

# ── Утилиты ──────────────────────────────────────
def pill_style(sc):
    if sc >= 65: c,bg = "#1DF5A0","rgba(29,245,160,.15)"
    elif sc >= 35: c,bg = "#F5A51D","rgba(245,165,29,.15)"
    else: c,bg = "#F5401D","rgba(245,64,29,.15)"
    return c, bg

def bar_col(sc):
    if sc >= 65: return "#1DF5A0"
    if sc >= 35: return "#F5A51D"
    return "#F5401D"

def html_card(file_name, top_results, cv_text, show_kw):
    rows = ""
    for i, r in enumerate(top_results):
        sc = r["score"]
        c, bg = pill_style(sc)
        bc = bar_col(sc)
        rows += f"""
        <div style="display:flex;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid #2A2A38;">
          <span style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#8B8AA0;min-width:22px;">#{i+1}</span>
          <span style="flex:1;font-size:14px;font-weight:500;color:#F0EFF8;">{r['job']}</span>
          <div style="width:110px;height:4px;background:#2A2A38;border-radius:2px;flex-shrink:0;">
            <div style="height:4px;border-radius:2px;background:{bc};width:{min(sc,100)}%;"></div>
          </div>
          <span style="font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:600;
                       color:{c};background:{bg};border-radius:6px;padding:3px 10px;
                       flex-shrink:0;min-width:46px;text-align:center;">{sc}%</span>
        </div>"""

    kw_html = ""
    if show_kw:
        stop = {"и","в","на","с","по","для","или","что","как","the","and","or","to","of","a","an","is","in","at"}
        words = re.findall(r'\b[a-zA-Zа-яА-Я]{4,}\b', cv_text.lower())
        freq = {}
        for w in words:
            if w not in stop: freq[w] = freq.get(w,0)+1
        kws = sorted(freq, key=freq.get, reverse=True)[:10]
        tags = "".join(f'<span style="font-family:JetBrains Mono,monospace;font-size:11px;color:#8B8AA0;background:#1A1A24;border:1px solid #2A2A38;border-radius:4px;padding:3px 9px;">{k}</span>' for k in kws)
        kw_html = f"""
        <div style="margin-top:14px;">
          <div style="font-size:10px;text-transform:uppercase;letter-spacing:.1em;color:#8B8AA0;margin-bottom:8px;">Ключевые слова</div>
          <div style="display:flex;flex-wrap:wrap;gap:5px;">{tags}</div>
        </div>"""

    name = file_name.replace('.pdf','')
    h = 100 + len(top_results)*62 + (120 if show_kw else 0)
    html = f"""<!DOCTYPE html><html><head>
    <link href="https://fonts.googleapis.com/css2?family=Syne:wght@500;600&family=JetBrains+Mono&display=swap" rel="stylesheet">
    <style>*{{box-sizing:border-box;margin:0;padding:0;}}body{{background:transparent;font-family:'Syne',sans-serif;}}</style>
    </head><body>
    <div style="background:#111118;border:1px solid #2A2A38;border-radius:14px;padding:20px 22px;">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
        <span style="font-size:15px;font-weight:600;color:#F0EFF8;">{name}</span>
        <span style="font-family:'JetBrains Mono',monospace;font-size:10px;color:#8B8AA0;background:#1A1A24;border:1px solid #2A2A38;border-radius:4px;padding:2px 8px;">.pdf</span>
      </div>
      <div style="font-size:10px;text-transform:uppercase;letter-spacing:.1em;color:#8B8AA0;margin-bottom:6px;">Лучшие совпадения</div>
      {rows}
      {kw_html}
    </div>
    </body></html>"""
    return html, h

def html_metric(val, label, sub):
    return f"""<!DOCTYPE html><html><head>
    <link href="https://fonts.googleapis.com/css2?family=Syne:wght@700&family=JetBrains+Mono:wght@300&display=swap" rel="stylesheet">
    <style>*{{margin:0;padding:0;box-sizing:border-box;}}body{{background:transparent;font-family:'Syne',sans-serif;}}</style>
    </head><body>
    <div style="background:#111118;border:1px solid #2A2A38;border-radius:12px;padding:16px 18px;height:90px;">
      <div style="font-size:10px;text-transform:uppercase;letter-spacing:.1em;color:#8B8AA0;margin-bottom:8px;">{label}</div>
      <div style="font-size:26px;font-weight:700;letter-spacing:-1px;color:#F0EFF8;">{val}</div>
      <div style="font-size:11px;color:#8B8AA0;margin-top:4px;font-family:'JetBrains Mono',monospace;">{sub}</div>
    </div>
    </body></html>"""

@st.cache_resource
def get_sheet():
    try:
        if not os.path.exists("credentials.json"): return None
        creds = Credentials.from_service_account_file("credentials.json",
            scopes=["https://spreadsheets.google.com/feeds","https://www.googleapis.com/auth/drive"])
        return gspread.authorize(creds).open("HR CV Results").sheet1
    except: return None

@st.cache_data
def load_jobs(path="jobs2.csv"):
    df = pd.read_csv(path, sep=';')
    df.columns = df.columns.str.strip()
    return df

def extract_text(file):
    try:
        with pdfplumber.open(file) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    except: return ""

def match_cv(cv_text, job_texts):
    if not cv_text.strip(): return np.zeros(len(job_texts))
    vec = TfidfVectorizer(ngram_range=(1,2))
    m = vec.fit_transform([cv_text]+job_texts)
    return np.nan_to_num(cosine_similarity(m[0:1], m[1:])[0], nan=0.0)

def save_sheets(sheet, name, results):
    if not sheet: return
    try:
        if not sheet.get_all_values():
            sheet.append_row(["Дата","Кандидат","Вакансия 1","%","Вакансия 2","%","Вакансия 3","%"])
        row = [datetime.now().strftime("%Y-%m-%d %H:%M"), name]
        for r in results[:3]: row += [r["job"], r["score"]]
        sheet.append_row(row)
    except: pass

# ── Sidebar ──────────────────────────────────────
with st.sidebar:
    components.html("""<!DOCTYPE html><html><head>
    <link href="https://fonts.googleapis.com/css2?family=Syne:wght@800&family=JetBrains+Mono:wght@300&display=swap" rel="stylesheet">
    <style>*{margin:0;padding:0;}body{background:transparent;font-family:'Syne',sans-serif;}</style>
    </head><body>
    <div style="background:#18181F;border-bottom:1px solid #2A2A38;padding:22px 18px 18px;margin:-8px -8px 0;">
      <div style="font-size:22px;font-weight:800;color:#F0EFF8;">⬡ AI<span style="color:#6C63FF;">HR</span></div>
      <div style="font-size:10px;color:#8B8AA0;letter-spacing:.12em;margin-top:4px;font-family:'JetBrains Mono',monospace;">INTERNAL MOBILITY SYSTEM</div>
    </div>
    </body></html>""", height=88)

    top_n = st.slider("Топ совпадений", 1, 10, 3)
    min_score = st.slider("Мин. порог %", 0, 80, 0)
    st.markdown("---")
    show_chart = st.checkbox("График совпадений", value=True)
    show_kw    = st.checkbox("Ключевые слова CV", value=True)
    st.markdown("---")
    sheet = get_sheet()
    st.markdown(f'<p style="font-size:13px;color:#F0EFF8;font-family:Syne,sans-serif;">{"🟢 Google Sheets подключён" if sheet else "🔴 Нет подключения"}</p>', unsafe_allow_html=True)
    if not sheet: st.caption("Добавьте credentials.json")
    st.markdown("---")
    jobs_upload = st.file_uploader("Другой jobs.csv", type="csv")

# ── Load jobs ─────────────────────────────────────
try:
    df_jobs = pd.read_csv(jobs_upload, sep=';') if jobs_upload else load_jobs()
    df_jobs.columns = df_jobs.columns.str.strip()
    job_texts = (df_jobs["Skills"].fillna("")+" "+df_jobs["Description"].fillna("")).tolist()
    JOBS_OK = True
except Exception as e:
    st.error(f"Ошибка загрузки вакансий: {e}"); JOBS_OK = False

# ── Top bar ───────────────────────────────────────
components.html("""<!DOCTYPE html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@700&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
<style>*{margin:0;padding:0;box-sizing:border-box;}body{background:transparent;font-family:'Syne',sans-serif;}</style>
</head><body>
<div style="display:flex;align-items:center;justify-content:space-between;padding-bottom:18px;border-bottom:1px solid #2A2A38;margin-bottom:4px;">
  <span style="font-size:22px;font-weight:700;letter-spacing:-.5px;color:#F0EFF8;">AI Internal <span style="color:#6C63FF;">Mobility</span></span>
  <span style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#1DF5A0;background:rgba(29,245,160,.08);border:1px solid rgba(29,245,160,.2);border-radius:20px;padding:4px 12px;">● LIVE</span>
</div>
</body></html>""", height=50)

tab1, tab2, tab3 = st.tabs(["  Анализ CV  ","  Рейтинг  ","  Вакансии  "])

# ══ TAB 1 ════════════════════════════════════════
with tab1:
    uploaded = st.file_uploader("PDF резюме", type="pdf", accept_multiple_files=True, label_visibility="collapsed")

    if not uploaded:
        components.html("""<!DOCTYPE html><html><head><style>*{margin:0;padding:0;}body{background:transparent;font-family:sans-serif;text-align:center;padding:50px 20px;color:#8B8AA0;}</style></head><body>
        <div style="font-size:36px;opacity:.15;margin-bottom:12px;">⬡</div>
        <div style="font-size:14px;">Загрузите одно или несколько резюме PDF</div>
        <div style="font-size:12px;margin-top:6px;opacity:.6;">или отправьте боту в Telegram</div>
        </body></html>""", height=140)

    elif JOBS_OK:
        all_results = []
        progress = st.progress(0)
        n_analyzed, score_sum = 0, 0

        for i, file in enumerate(uploaded):
            progress.progress((i+1)/len(uploaded))
            cv_text = extract_text(file)
            if not cv_text.strip():
                st.error(f"Не удалось извлечь текст: {file.name}"); continue

            scores = match_cv(cv_text, job_texts)
            df_s = df_jobs.copy()
            df_s["score"] = scores
            df_s["pct"]   = (df_s["score"]*100).round().astype(int)
            df_sorted = df_s.sort_values("score", ascending=False)
            df_top    = df_sorted[df_sorted["pct"] >= min_score].head(top_n)

            top_results = [{"job":r["Job Title"],"score":int(r["pct"])} for _,r in df_top.iterrows()]
            if not top_results:
                st.warning(f"{file.name}: нет совпадений выше {min_score}%"); continue

            n_analyzed += 1
            score_sum  += top_results[0]["score"]
            save_sheets(sheet, file.name.replace(".pdf",""), top_results)
            all_results.append({"Кандидат":file.name.replace(".pdf",""),"Лучшая вакансия":top_results[0]["job"],"Match %":top_results[0]["score"]})

            # ── Рендер карточки через components.html ──
            card_html, card_h = html_card(file.name, top_results, cv_text, show_kw)
            components.html(card_html, height=card_h, scrolling=False)

            # ── График ──
            if show_chart and len(df_sorted) >= 2:
                chart_df = df_sorted.head(min(7, len(df_sorted)))
                fig = go.Figure(go.Bar(
                    x=chart_df["pct"], y=chart_df["Job Title"], orientation="h",
                    marker=dict(color=chart_df["pct"],
                        colorscale=[[0,"#F5401D"],[0.4,"#F5A51D"],[0.7,"#1DF5A0"]],
                        cmin=0, cmax=100, line=dict(width=0)),
                    text=chart_df["pct"].astype(str)+"%",
                    textposition="outside",
                    textfont=dict(color="#8B8AA0", size=11, family="JetBrains Mono")
                ))
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=max(180, len(chart_df)*36),
                    margin=dict(l=0,r=60,t=0,b=0), showlegend=False,
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0,120]),
                    yaxis=dict(showgrid=False, zeroline=False, autorange="reversed",
                               tickfont=dict(color="#8B8AA0", size=12, family="Syne"))
                )
                with st.expander(f"График — {file.name.replace('.pdf','')}"):
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})

            with st.expander(f"Все вакансии — {file.name.replace('.pdf','')}"):
                cols = [c for c in ["Job Title","pct","Skills"] if c in df_sorted.columns]
                st.dataframe(df_sorted[cols].rename(columns={"pct":"Match %"}).reset_index(drop=True), use_container_width=True)

        progress.empty()

        if n_analyzed > 0:
            avg = round(score_sum/n_analyzed)
            c1,c2,c3,c4 = st.columns(4)
            for col, val, lbl, sub in [
                (c1, str(n_analyzed), "Проанализировано", "резюме"),
                (c2, f"{avg}%", "Средний match", "топ-1 вакансия"),
                (c3, str(len(df_jobs)), "Вакансий в базе", "из jobs2.csv"),
                (c4, "✓" if sheet else "—", "Google Sheets", "сохранено" if sheet else "нет соединения"),
            ]:
                with col:
                    components.html(html_metric(val, lbl, sub), height=100)

        st.session_state["all_results"] = all_results

# ══ TAB 2 ════════════════════════════════════════
with tab2:
    results = st.session_state.get("all_results", [])
    if not results:
        components.html("""<!DOCTYPE html><html><head><style>body{background:transparent;text-align:center;padding:50px;color:#8B8AA0;font-family:sans-serif;margin:0;}</style></head><body>
        <div style="font-size:36px;opacity:.15;margin-bottom:12px;">⬡</div>
        <div style="font-size:14px;">Загрузите резюме на вкладке «Анализ CV»</div>
        </body></html>""", height=140)
    else:
        df_rank = pd.DataFrame(results).sort_values("Match %", ascending=False).reset_index(drop=True)
        rows_html = ""
        for i, row in df_rank.iterrows():
            sc = int(row["Match %"])
            c, bg = pill_style(sc)
            rows_html += f"""
            <div style="display:flex;align-items:center;gap:14px;padding:12px 16px;
                        background:#18181F;border:1px solid #2A2A38;border-radius:10px;margin-bottom:8px;">
              <span style="font-family:'JetBrains Mono',monospace;font-size:13px;color:#8B8AA0;min-width:24px;">{i+1:02d}</span>
              <div style="flex:1;">
                <div style="font-size:14px;font-weight:500;color:#F0EFF8;">{row['Кандидат']}</div>
                <div style="font-size:12px;color:#8B8AA0;margin-top:2px;">{row['Лучшая вакансия']}</div>
              </div>
              <span style="font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:600;
                           color:{c};background:{bg};border-radius:6px;padding:3px 10px;">{sc}%</span>
            </div>"""

        h = 60 + len(df_rank)*70
        components.html(f"""<!DOCTYPE html><html><head>
        <link href="https://fonts.googleapis.com/css2?family=Syne:wght@500&family=JetBrains+Mono&display=swap" rel="stylesheet">
        <style>*{{margin:0;padding:0;box-sizing:border-box;}}body{{background:transparent;font-family:'Syne',sans-serif;padding:4px 0;}}</style>
        </head><body>
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:#8B8AA0;margin-bottom:14px;">Рейтинг кандидатов</div>
        {rows_html}
        </body></html>""", height=h, scrolling=False)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        csv = df_rank.to_csv(index=False).encode("utf-8")
        st.download_button("Скачать CSV", data=csv,
            file_name=f"ranking_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", mime="text/csv")

# ══ TAB 3 ════════════════════════════════════════
with tab3:
    if not JOBS_OK:
        st.error("Не удалось загрузить вакансии")
    else:
        search = st.text_input("Поиск", placeholder="Data Analyst, Python, SQL...", label_visibility="collapsed")
        filtered = df_jobs
        if search:
            mask = df_jobs.apply(lambda r: search.lower() in str(r).lower(), axis=1)
            filtered = df_jobs[mask]

        rows_html = ""
        for _, row in filtered.iterrows():
            title  = row.get("Job Title","—")
            skills = str(row.get("Skills",""))
            s_short = skills[:90]+"…" if len(skills)>90 else skills
            rows_html += f"""
            <div style="display:flex;align-items:center;justify-content:space-between;
                        padding:10px 14px;border-bottom:1px solid #2A2A38;">
              <div>
                <div style="font-size:14px;font-weight:500;color:#F0EFF8;">{title}</div>
                <div style="font-size:11px;color:#8B8AA0;margin-top:2px;">{s_short}</div>
              </div>
              <span style="font-family:'JetBrains Mono',monospace;font-size:10px;color:#9D97FF;
                           background:rgba(108,99,255,.1);border:1px solid rgba(108,99,255,.2);
                           border-radius:4px;padding:2px 8px;flex-shrink:0;margin-left:12px;">открыта</span>
            </div>"""

        h = max(200, len(filtered)*54+20)
        components.html(f"""<!DOCTYPE html><html><head>
        <link href="https://fonts.googleapis.com/css2?family=Syne:wght@500&family=JetBrains+Mono&display=swap" rel="stylesheet">
        <style>*{{margin:0;padding:0;box-sizing:border-box;}}body{{background:transparent;font-family:'Syne',sans-serif;}}</style>
        </head><body>
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:#8B8AA0;margin-bottom:12px;">База вакансий — {len(df_jobs)} позиций</div>
        <div style="background:#111118;border:1px solid #2A2A38;border-radius:12px;overflow:hidden;">
          {rows_html if rows_html else '<div style="text-align:center;padding:40px;color:#8B8AA0;">Ничего не найдено</div>'}
        </div>
        </body></html>""", height=h, scrolling=True)

        if search: st.caption(f"Найдено: {len(filtered)} из {len(df_jobs)}")