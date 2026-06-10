# QlSAD User Manual
## Quantum Logs and Seismic Advanced Database
### End-User Guide — Version 1.0

---

# WHAT IS QlSAD?

QlSAD is your company's geological intelligence workspace. Think of it as a smart
geological workstation that lives in your web browser. You can upload well logs,
view seismic data, ask an AI assistant geological questions, search SharePoint
documents, and generate petrophysical reports — all in one place.

You do not need to install anything. You just open your browser and go.

---

# HOW TO OPEN THE APPLICATION

```
In your browser, navigate to:

  http://qlsad.noc.ly          ← your company URL (ask IT for the exact address)

or if running locally:

  http://localhost:8501
```

You will see the QlSAD home page with the navigation sidebar on the left.

---

# THE NAVIGATION SIDEBAR

On the left side of every page you will see the navigation menu:

```
📊 Well Logs              ← Upload and view LAS files
📊 Well Log Dashboard     ← Advanced multi-track display
🔗 Correlation Panel      ← Compare multiple wells side by side
⚫ Crossplot              ← RHOB–NPHI, Pickett, M–N, RQI–FZI plots
🛢️ Reservoir Dashboard    ← Net pay, heterogeneity, volumetrics
🌊 Seismic Viewer         ← Upload and view SEG-Y seismic files
🌊 Seismic Dashboard      ← Full seismic interpretation workspace
🤖 AI Assistant           ← Ask geological questions, extract entities
📁 SharePoint             ← Browse and search company documents
⚡ Job Monitor            ← Track background processing jobs
```

---

# UNDERSTANDING THE LAS CACHE KEY
## (The Most Important Concept in QlSAD)

**What is it?**

When you upload a LAS file on the Well Logs page, QlSAD does three things:
1. Reads and parses all the curves
2. Stores the data in a fast temporary memory (called Redis cache)
3. Gives you back a **cache key** — a short reference code

The cache key looks like this:
```
las_data:ui_A1_NC174_Zelten_Formation_las
```

**Why do you need it?**

The cache key is your ticket. Every other page — Crossplot, Reservoir Dashboard,
Well Log Dashboard, AI Interpretation — needs to know which well's data to use.
Instead of uploading the file again, you just paste the cache key.

**It is exactly like a hospital wristband number.**
The doctor does not need to re-examine you every time — they just look up your
patient number and all your records appear instantly.

**How long does it last?**

The cache key is valid for **2 hours** after you parse the file.
If it expires, simply re-upload the LAS file on the Well Logs page to get a
fresh cache key.

**Step-by-step workflow:**

```
STEP 1: Go to "Well Logs" page
        → Upload your .las file
        → Click "Parse LAS"
        → You will see: ✅ Parsed A1-NC174 — 12 curves, 12,450 samples

STEP 2: COPY THE CACHE KEY shown in the success message
        Example: las_data:ui_A1_NC174_Zelten_Formation_las

STEP 3: Go to any other page (Crossplot, Reservoir Dashboard, etc.)
        → Paste the cache key in the "LAS cache key" field
        → Click Load or Run
        → Your well data appears instantly
```

**Where the cache key appears:**

```
✅ Parsed A1-NC174 — 12 curves, 12,450 samples
   Cache key: las_data:ui_A1_NC174_Zelten_Formation_las   ← COPY THIS
```

---

# PAGE-BY-PAGE USER GUIDE

---

## PAGE 1 — WELL LOGS
### *Start here every session*

**What it does:** Upload a LAS file, view the raw log curves, and optionally
run petrophysical calculations.

**Step by step:**

```
1. Sidebar → "Upload LAS file"
   → Click Browse → select your .las file from your computer
   → The file name appears

2. Choose your basin:
   SIRTE     ← for Zelten, Beda, Waha, Dahra, Nubian wells
   MURZUQ    ← for Mamuniyat, Akakus wells
   GHADAMES  ← for Acacus wells

3. Leave "Normalise & despike" checked (recommended)

4. Click "▶ Parse LAS"

5. Wait 3–10 seconds. You will see:
   ✅ Parsed [Well Name] — [N] curves, [N] samples

6. COPY THE CACHE KEY — you will need it on every other page.

7. The display automatically shows four tabs:
   📈 Log Tracks   ← GR, RHOB/NPHI, RT, Caliper
   🧮 Petrophysics ← After you run petrophysics (see below)
   📋 Reservoir    ← Summary KPIs
   ⚫ Crossplot    ← Quick RHOB–NPHI view

8. Optional: Run petrophysics:
   → Sidebar: choose Lithology (carbonate or clastic)
   → Type the Formation name (e.g. ZELTEN)
   → Click "▶ Run Petrophysics"
   → See Vsh, PHIE, Sw, Perm curves appear
   → See net pay, N/G, average PHIE, Sw metrics
```

**Tips:**
- The yellow band on the log tracks shows the net pay interval
- The RHOB–NPHI crossplot shows yellow fill where gas effect is detected
- The GR dotted lines at 15 API (clean) and 120 API (shale) are calibrated for the Sirte Basin

---

## PAGE 2 — WELL LOG DASHBOARD
### *Professional multi-track display for presentations*

**What it does:** Builds a publication-quality multi-track log figure
using your cached LAS data, with formation top overlays.

**Step by step:**

```
1. Sidebar → paste your LAS cache key from the Well Logs page
   → Click "📂 Load Dataset"

2. Add formation tops (optional):
   → Type in the box:
      Top Zelten=2430.0
      Base Zelten=2465.5
      Top Heira=2380.0

3. Choose which tracks to show:
   ☑ Show petrophysics track   (requires running petro first)
   ☑ Show sonic track          (if DT curve is available)
   ☑ Show caliper track        (if CALI is available)

4. Set depth range (e.g. 2000 to 3500)

5. The figure updates automatically

6. Click "⬇️ Download as HTML" to save for a presentation
```

**What you will see:**
```
Track 1: GR with clean/shale baselines and green fill
Track 2: RHOB (red) and NPHI (blue) with gas crossover shading
Track 3: RT on log scale with green hydrocarbon shading above 10 Ωm
Track 4: Vsh/PHIE/Sw fill tracks with net pay in gold
Formation top lines across all tracks in blue dashed lines
```

---

## PAGE 3 — CORRELATION PANEL
### *Compare multiple wells across the field*

**What it does:** Loads 2–6 wells side by side, runs cross-correlation
on any curve, and propagates formation tops from a reference well.

**Step by step:**

```
1. Sidebar → choose "Number of wells" (2–6)

2. For each well:
   → Paste LAS cache key
   → Type a display label (e.g. "A1-NC174", "B2-NC115")

3. Click "📂 Load All Wells"

4. Select the correlation curve (GR is recommended)

5. Click "📐 Run Cross-Correlation"
   → You will see a table like:
      Well A      → Well B       Shift    Correlation  Quality
      A1-NC174      B2-NC115    +12.5 m     0.72        🟢 Good

6. To propagate formation tops:
   → Set "Source well index" to 1 (the reference well)
   → Type "Top_Zelten" and depth 2430.0
   → Click "🔗 Propagate Formation Top"
   → QlSAD predicts where Top Zelten should be in every other well
```

**What the correlation quality means:**
```
🟢 Good  (r > 0.60) → Wells are stratigraphically similar. Trust the shift.
🟡 Fair  (r 0.40–0.60) → Some similarity. Use with caution.
🔴 Poor  (r < 0.40) → Correlation is unreliable for this interval.
```

---

## PAGE 4 — CROSSPLOT
### *Lithology and fluid identification*

**What it does:** Generates RHOB–NPHI, Pickett, M–N lithology, and
RQI–FZI crossplots from your cached LAS data.

**Step by step:**

```
1. Sidebar → paste your LAS cache key
   → Click "📂 Load"

2. Choose "Colour points by":
   Depth      ← colour by depth (default, shows trends)
   GR         ← colour by gamma ray (identifies shale)
   Vsh        ← colour by shale volume
   Sw         ← colour by water saturation
   PHIE       ← colour by porosity
   Net Pay    ← green = pay, red = non-pay

3. Tab 1 — RHOB–NPHI:
   → Shows data cloud with three matrix lines:
      Red dashed   = Calcite (2.71 g/cc)  ← Zelten, Beda
      Orange dashed = Dolomite (2.87 g/cc) ← some Sirte carbonates
      Green dashed  = Quartz (2.65 g/cc)  ← Mamuniyat, Nubian
   → Points above the calcite line (towards NPHI axis) = gas effect
   → Points below the calcite line = tight/dense rock

4. Tab 2 — Pickett Plot:
   → Set the correct Rw for your formation:
      Zelten:   0.038 Ωm
      Mamuniyat: 0.080 Ωm
   → Dotted contour lines show Sw = 100%, 80%, 60%, 40%, 20%
   → Points on the Sw=100% line = water-bearing
   → Points near Sw=20–40% = hydrocarbon-bearing

5. Tab 3 — M–N Lithology:
   → Star symbols show mineral endpoints
   → Your data cloud should cluster near the correct mineral
   → Requires DT (sonic) curve

6. Tab 4 — RQI–FZI:
   → Requires petrophysics to have been run first
   → Points along the same diagonal line = same flow zone
   → FZI > 2.0 = excellent reservoir quality
```

**IMPORTANT:** The PHIE and PERM curves needed for Pickett and RQI–FZI tabs
come from the petrophysics computation. Run petrophysics on the Well Logs page
first before using these tabs.

---

## PAGE 5 — RESERVOIR DASHBOARD
### *Net pay summary, heterogeneity, volumetrics*

**What it does:** Loads a LAS file, runs the full petrophysical workflow
automatically, and displays the reservoir characterisation results with
optional AI interpretation.

**Step by step:**

```
1. Sidebar → paste LAS cache key
   → Select basin (SIRTE, MURZUQ, GHADAMES)
   → Select lithology (carbonate or clastic)
   → Type formation name (e.g. ZELTEN)

2. Click "📂 Load & Run"
   → All petrophysics runs automatically
   → In 5–15 seconds you will see the KPI row:

   ┌──────┬──────┬──────┬──────┬──────┬──────┐
   │Gross │Net   │N/G   │Avg   │Avg   │Avg   │
   │Thick.│Pay   │      │PHIE  │Sw    │Perm  │
   │45.0m │18.5m │0.411 │12.1% │34.8% │25.2mD│
   └──────┴──────┴──────┴──────┴──────┴──────┘

3. Tab 1 — Pay Intervals:
   → Table of all individual pay zones with top, base, thickness
   → Fluid contacts predicted (OWC, GWC)

4. Tab 2 — Heterogeneity:
   → Lorenz coefficient (0.0 = perfectly uniform, 1.0 = extremely heterogeneous)
   → Dykstra-Parsons coefficient
   → Permeability histogram

5. Tab 3 — Log Profiles:
   → Vsh, PHIE, Sw, Permeability tracks with net pay highlight

6. Tab 4 — AI Interpretation:
   → Only available if Azure OpenAI is configured
   → Click "🤖 AI Interpretation" in the sidebar
   → Wait 10–20 seconds
   → The AI writes a geological narrative for the interval
   → Includes: reservoir quality classification, fluid type, flags, recommendations

7. Volumetrics:
   → Sidebar → enter Drainage area (km²) and Oil FVF (Bo)
   → STOIIP appears in the top KPI row
```

---

## PAGE 6 — SEISMIC VIEWER
### *Upload and view SEG-Y files*

**What it does:** Upload a SEG-Y seismic file and view inline/crossline
sections, survey geometry, and text header.

**Step by step:**

```
1. Sidebar → "Upload SEG-Y" → Browse → select .segy or .sgy file
   → "Max traces to load": use 20,000 for a quick look (0 = all, can be slow)
   → Click "▶ Parse Survey"
   → Wait — large files take 15–60 seconds

2. Tab: Survey Metadata
   → Shows survey type (2D or 3D), total traces, record length, bin size
   → Survey footprint map (CDP X/Y locations)
   → Text header content

3. Tab: Sections
   → Choose "Inline" or "Crossline"
   → Use the slider to navigate to your chosen line
   → Set time window (e.g. 0 to 3000 ms)
   → Click "📊 Display Section"
   → The seismic section appears as a colour variable-density display

4. Tab: Attributes
   → Select the inline you want
   → Choose attributes: Envelope, Sweetness, etc.
   → Click "🎨 Compute & Display"
   → Side-by-side original + attribute panels

5. Tab: Well Tie
   → Paste LAS cache key (needs DT and RHOB curves)
   → Set wavelet frequency (35 Hz is a good starting point for Sirte)
   → Click "🔗 Generate Well Tie"
   → Synthetic seismogram appears overlaid on the real seismic
```

---

## PAGE 7 — AI ASSISTANT
### *Ask geological questions, extract entities, generate reports*

**What it does:** A geological AI assistant powered by Azure OpenAI
with full knowledge of Libyan formations and petrophysical methods.

> **Note:** This page requires Azure OpenAI to be configured.
> If you see a red error banner, contact your IT administrator.

### Tab 1 — Chat

**What it does:** Direct geological conversation with GPT-4o.

**Examples of questions you can ask:**

```
"What are the typical porosity values for the Zelten Formation in the Sirte Basin?"

"What is the difference between Archie and Simandoux water saturation equations?"

"The GR in my Zelten interval is between 12 and 35 API. What does this tell me?"

"My well shows high RT (>50 Ωm) but low PHIE (< 5%). What could explain this?"

"What is the Lorenz coefficient and how do I interpret a value of 0.62?"

"Compare the reservoir quality of Mamuniyat vs Akakus formations in Murzuq Basin."

"Write a brief geological description of the Intisar field."
```

**Direct Chat mode vs RAG mode:**
```
💬 Direct Chat    → GPT-4o answers from its geological knowledge
                    (faster, works without any documents loaded)

📚 RAG mode       → GPT-4o answers from YOUR uploaded company documents
                    (more accurate for your specific wells and fields)
                    (requires documents to be ingested first — see Tab 2)
```

### Tab 2 — Ingest Documents

**What it does:** Upload PDF geological reports into the AI knowledge base.
Once ingested, the AI can answer questions about those specific documents.

```
1. Click "Upload PDF documents" → select one or more PDFs
   (well completion reports, formation evaluation reports, DST reports, etc.)

2. Set "Max pages per document" (0 = all pages, use 50 for large reports)

3. Click "📥 Ingest to Knowledge Base"

4. Wait 20–60 seconds per document (the AI reads and indexes every page)

5. You will see:
   ✅ A1-NC174_FE_Report.pdf — Type: FORMATION_EVALUATION | Pages: 45 | Chunks: 87
      Basins detected: SIRTE
      Formations: Zelten, Heira

6. Now go to Tab 1 → switch mode to "📚 RAG Document Q&A"
   → Ask questions about your specific documents
   → The AI will cite which page it got the answer from
```

### Tab 3 — Entity Extraction

**What it does:** Automatically extracts structured geological data
from report text. Useful for getting data into tables quickly.

```
1. Choose extraction type:
   All Geological Entities     ← wells, formations, fields, depths, DST results
   Reservoir Summary           ← porosity, Sw, net pay, recovery factor
   DST Test Results            ← flow rates, pressures, buildup

2. Paste text OR upload a PDF

3. Click "🔍 Extract Entities"

4. You get a structured JSON output. Example:

   {
     "wells": [{"name": "A1-NC174", "field": "Zelten", "operator": "NOC"}],
     "formations": [{"name": "Zelten", "basin": "Sirte", "type": "reservoir"}],
     "petrophysical_values": [
       {"parameter": "net_pay_m", "value": 18.5, "formation": "Zelten"},
       {"parameter": "avg_porosity_pct", "value": 12.1}
     ],
     "test_results": [
       {"test_type": "DST", "interval": "2430-2465m", "oil_rate_bopd": 850}
     ]
   }
```

### Tab 4 — Report Generation

**What it does:** Generates a formal petrophysical evaluation report
using AI. Fill in the well data and click generate.

```
Required fields:
  Well name:    A1-NC174
  Field name:   Zelten
  Formation:    Zelten Carbonate
  Basin:        SIRTE
  Operator:     NOC Libya

Optional (from petrophysics):
  Gross thickness: 45.0 m
  Net pay:         18.5 m
  Avg PHIE:        0.121
  Avg Sw:          0.348
  Avg Perm:        25.2 mD

Click "📝 Generate Report" → 15–30 second wait →
A formal technical report appears with:
  - Formation description
  - Petrophysical interpretation
  - Reservoir quality assessment
  - Pay interval summary
  - Recommendations

Click "⬇️ Download Report (.md)" to save
```

---

## PAGE 8 — SHAREPOINT
### *Browse and search your company's geological documents*

```
Tab 1 — Browse:
  → Select your SharePoint site from the dropdown
  → Select the document library
  → Browse folders and files
  → Click any geological file (.las, .segy, .pdf) to see its metadata
  → Click "Download" to get the file

Tab 2 — Search:
  → Type any geological search term:
      "Zelten Formation petrophysics"
      "seismic interpretation Sirte Basin 2022"
      "DST test Mamuniyat"
  → Results show files from all SharePoint sites
  → Click a result to download

Tab 3 — Well Lookup:
  → Type a UWI (Unique Well Identifier): A1-NC174
  → All documents associated with that well appear
```

---

## PAGE 9 — JOB MONITOR
### *Track long-running background jobs*

When you process very large files (a 500-trace SEG-Y, a 300-page PDF),
QlSAD sends the job to a background queue. The Job Monitor shows you
what is happening.

```
Left panel — Submit Job:
  → Choose job type (LAS Parse, SEG-Y Ingest, PDF Extract, PDF → RAG)
  → Upload the file
  → Click "🚀 Submit Job"
  → You get a Task ID

Right panel — Active Jobs:
  → Your job appears with a progress bar
  → States: ⏳ PENDING → 🔄 PROGRESS → ✅ SUCCESS
  → Click "Inspect Job" tab → paste Task ID → see full result

Queue Metrics:
  → How many jobs are waiting
  → How many workers are online
```

---

# CORPORATE SHOWCASE MEMO
## What QlSAD Looks Like in Your Environment

---

```
INTERNAL MEMO

TO:   Petroleum Engineering & Geoscience Teams
FROM: Digital Transformation — IT
RE:   QlSAD Platform Demo — What to Expect
DATE: June 2026

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SCENARIO: Day-in-the-life of a petrophysicist at NOC Libya
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

08:30 — You arrive. You have a LAS file from the new A1-NC174ST
        sidetrack. You need a quick petrophysical evaluation of
        the Zelten Formation interval 2420–2475 m.

09:00 WELL LOGS PAGE
━━━━━━━━━━━━━━━━━━━
→ You upload: A1-NC174ST_Zelten_2023.las (2.3 MB)
→ Basin: SIRTE
→ Click Parse LAS

  ✅ Parsed A1-NC174ST — 14 curves, 16,840 samples (2000–3500m)
  Cache key: las_data:ui_A1_NC174ST_Zelten_2023_las

  Available curves: GR, RHOB, NPHI, RT, MSFL, DT, PE,
                    CALI, SP, DRHO, TENS, NGAS, NRAT, RHOC

→ You click "▶ Run Petrophysics"
  Lithology: carbonate | Formation: ZELTEN

  ✅ Net pay: 22.5 m | N/G: 0.49 | Avg PHIE: 13.4% | Avg Sw: 32.1%
  Cache key still valid.

09:15 WELL LOG DASHBOARD
━━━━━━━━━━━━━━━━━━━━━━━
→ Paste cache key: las_data:ui_A1_NC174ST_Zelten_2023_las
→ Add formation tops:
     Top Zelten = 2422.0
     Base Zelten = 2474.5
     Top Heira = 2388.0
→ Load Dataset → a 6-track figure appears instantly

  Track 1: GR — mostly < 35 API (clean carbonate confirmed)
  Track 2: RHOB–NPHI — good crossover in 2435–2460 m
  Track 3: RT — values 15–180 Ωm (hydrocarbon-bearing zone clear)
  Track 4: Vsh/PHIE/Sw — gold net pay band from 2424 to 2469 m
  Track 5: DT — 55–72 µs/ft (consistent with porous limestone)
  Track 6: PE — 3.1–3.4 (calcite-dominated lithology confirmed)

  Blue dashed "Top Zelten" line crosses all tracks at 2422 m.

→ Download as HTML for the team presentation.

09:45 CROSSPLOT PAGE
━━━━━━━━━━━━━━━━━━━
→ Paste cache key
→ Colour by: Net Pay
→ Tab 1 — RHOB–NPHI:
   Green points (net pay) cluster just left of the calcite line
   between ρ = 2.25 and 2.52 g/cc — excellent porosity cloud
   Gas crossover: 8.3% of points (minor, confirmed by PE = 3.2)

→ Tab 2 — Pickett Plot (Rw = 0.038 Ωm, Zelten):
   Net pay points cluster near Sw = 25–40% contour lines
   Water-bearing points confirm Rw estimate

→ Tab 4 — RQI–FZI:
   Most net pay points fall along FZI = 1.8–3.2 lines
   → Good to Excellent reservoir quality for this interval

10:15 RESERVOIR DASHBOARD
━━━━━━━━━━━━━━━━━━━━━━━━━
→ Paste cache key → Load & Run
→ Sidebar: Area = 12.5 km², Bo = 1.28

   ┌─────────────────────────────────────────────────┐
   │  Gross: 52.5 m  Net: 22.5 m  N/G: 0.429        │
   │  PHIE:  13.4%   Sw:  32.1%   Perm: 38.4 mD     │
   │  Lorenz: 0.38   Vdp: 0.41    RQI: 0.142        │
   │  STOIIP: 47.2 MMrb  (RF 35% → ~16.5 MMrb EUR)  │
   └─────────────────────────────────────────────────┘

   Pay Intervals table:
   ┌────────┬────────┬──────────┬────────┬────────┬──────────┐
   │ Top(m) │Base(m) │Thick.(m) │AvgPHIE │ AvgSw  │Perm (mD) │
   ├────────┼────────┼──────────┼────────┼────────┼──────────┤
   │ 2424.0 │ 2441.5 │   17.5   │ 14.2%  │ 29.8%  │  52.1    │
   │ 2448.0 │ 2453.0 │    5.0   │ 11.8%  │ 37.4%  │  18.3    │
   └────────┴────────┴──────────┴────────┴────────┴──────────┘
   Predicted OWC: 2471.5 m (medium confidence)

→ Click "🤖 AI Interpretation" (sidebar)

   AI Response (15 seconds later):
   "The A1-NC174ST sidetrack encountered a GOOD to EXCELLENT
   quality Eocene Zelten carbonate reservoir. Net porosity of
   13.4% and average water saturation of 32.1% using the Archie
   equation (Rw = 0.038 Ωm at 75°C) are consistent with
   producible hydrocarbon saturation. The interval 2424–2441.5 m
   represents the primary pay zone with permeability averaging
   52.1 mD — above the Zelten field threshold of 10 mD.
   RECOMMENDATION: Perforate the primary interval 2424–2441 m.
   Consider a DST to confirm the OWC prediction at 2471.5 m
   before committing to a sidetrack completion programme."

10:45 AI ASSISTANT — RAG MODE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
→ Tab 2: Ingest Documents
   Upload: A1-NC174_Original_Well_FE_Report_2018.pdf (112 pages)
   ✅ Ingested — 87 chunks indexed

→ Tab 1: Switch to RAG mode
   Question: "What was the porosity from the original 2018 well?
              How does it compare to the sidetrack?"

   AI Answer (with citations):
   "According to the 2018 Formation Evaluation Report (page 34),
   the original A1-NC174 encountered the Zelten Formation at
   2418 m with average PHIE of 11.2% and Sw of 38.5% [Source 1,
   p.34]. The sidetrack A1-NC174ST shows improved reservoir
   quality with PHIE of 13.4% and Sw of 32.1% — approximately
   2.2 porosity units higher and 6.4 saturation units lower,
   suggesting the sidetrack accessed better reservoir rock or
   a less water-swept area of the field."

11:15 SHAREPOINT
━━━━━━━━━━━━━━━━
→ Tab 3 — Well Lookup: UWI = A1-NC174
→ 7 documents found:
   A1-NC174_Well_Completion_Report_2018.pdf    (4.2 MB)
   A1-NC174_FE_Report_2018.pdf                (8.8 MB)
   A1-NC174_DST_1_Results.pdf                 (1.1 MB)
   A1-NC174_Core_Analysis_Zelten.xlsx         (0.8 MB)
   A1-NC174_Logs_LAS_v2.las                   (1.8 MB)
   A1-NC174_ST_Proposal_2022.pdf              (2.2 MB)
   A1-NC174_ST_Engineering_Design.pdf         (5.6 MB)

→ Click to download the DST report for comparison

11:30 — Done.
In 3 hours you have:
✅ Full petrophysical evaluation (Vsh, PHIE, Sw, Perm, net pay)
✅ Pay interval table and fluid contact prediction
✅ Crossplots for lithology and fluid confirmation
✅ STOIIP estimate
✅ AI-generated technical narrative
✅ Comparison with the original 2018 well data
✅ All relevant SharePoint documents located
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

# QUICK REFERENCE CARD

```
┌─────────────────────────────────────────────────────────────┐
│           QlSAD QUICK REFERENCE — LAS WORKFLOW              │
│                                                             │
│  1. Well Logs page → Upload .las → Parse                    │
│     → COPY the cache key  (valid 2 hours)                   │
│                                                             │
│  2. Paste cache key on any page to load your well data:     │
│     Well Log Dashboard  → multi-track display               │
│     Crossplot           → RHOB-NPHI, Pickett, M-N, FZI     │
│     Reservoir Dashboard → net pay, STOIIP, AI report        │
│     Seismic Dashboard   → well-to-seismic tie               │
│     Correlation Panel   → multi-well comparison             │
│                                                             │
│  3. If cache key expires → re-upload the LAS file           │
│                                                             │
│  BASINS:  SIRTE (carbonate) | MURZUQ (clastic) | GHADAMES  │
│                                                             │
│  KEY Rw:  Zelten 0.038 | Mamuniyat 0.080 | Acacus 0.085    │
│                                                             │
│  NET PAY: Vsh≤0.40 AND PHIE≥0.05 AND Sw≤0.65 AND RT≥2 Ωm  │
└─────────────────────────────────────────────────────────────┘
```

---

*QlSAD — Quantum Logs and Seismic Advanced Database*
*User Manual v1.0 — All rights reserved — NOC Libya / Internal Use*
