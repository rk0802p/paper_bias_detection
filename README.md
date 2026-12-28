# Research Paper Analyzer

A comprehensive, open-source web tool for analyzing academic papers for similarity and bias detection.

**Live Demo:** [https://paper-bias-detection-frontend.vercel.app/](https://paper-bias-detection-frontend.vercel.app/)

> **Note:** Similarity scoring measures TF-IDF overlap against abstracts and metadata returned by scholarly APIs (not full-text plagiarism checking). Section extraction uses Regex + optional spaCy NLP in parallel; bias scoring is handled by Gemini AI (with optional OpenRouter fallback).

![Landing Page](assets/screenshot-landing.png)

## Why This Tool?

### The Problem with Existing Solutions

Academic plagiarism detection is dominated by expensive, proprietary tools that lack critical features researchers actually need:

| Tool | Access / Pricing Model | Bias Detection | Self-Hosted | Academic DBs | Open Source |
|------|------------------------|----------------|-------------|--------------|-------------|
| **Turnitin** | Institutional licensing only | No | No | Limited | No |
| **iThenticate** | Commercial (pay-per-document) | No | No | Yes | No |
| **Grammarly** | Commercial subscription | No | No | Limited | No |
| **Copyscape** | Commercial (pay-per-search) | No | No | No (web only) | No |
| **This Tool** | **Free & Open-Source** | **Yes (AI-powered)** | **Yes** | **Yes (4 APIs + Gemini AI)** | **Yes** |

### What Existing Tools Are Missing

**1. No Bias Detection**
Turnitin, iThenticate, and Grammarly only detect text similarity. They completely ignore academic bias—a critical factor in research integrity. Our tool uses Google's Gemini AI to detect:
- Confirmation bias, Selection bias, Publication bias
- Funding bias, Citation bias, Methodology bias

**2. Restrictive Access & Paywalls**
- Turnitin requires institutional enterprise licensing and cannot be purchased individually by students or independent researchers
- Commercial tools like iThenticate require pay-per-document fees that are cost-prohibitive for students and independent researchers
- Individual researchers and students outside licensed institutions are locked out of direct access

**3. No Data Privacy**
Commercial tools upload your research to their servers. Some index submissions permanently. Our tool is **self-hosted**—your research never leaves your machine.

**4. Limited Transparency**
Proprietary tools are black boxes. You can't verify their algorithms or customize them. Our tool is fully open-source.

**5. No Actionable Feedback**
Traditional tools show similarity percentages without context. We provide:
- Section-by-section analysis (Title, Abstract, Methodology, Conclusions)
- Direct links to matching sources
- AI-generated suggestions for improvement

---

## Project Overview

Research Paper Analyzer is an AI-powered tool that reads academic papers (PDF), extracts main sections, and provides:

1. **Similarity Detection**: Evaluates TF-IDF overlap against abstracts and metadata of published academic work across **4 scholarly APIs** — CrossRef (130M+ works), arXiv (2M+ papers), OpenAlex (250M+ works), and Semantic Scholar (200M+ papers) — plus a **Gemini AI-powered search fallback** (not full-text plagiarism checking)
2. **AI Bias Analysis**: Detects 6 types of academic bias using Google's Gemini AI (with optional OpenRouter fallback) and provides actionable improvement suggestions

## Screenshots

### After Uploading pdf
![Landing Page](assets/Screenshot%20uploaded%20pdf.png)

### Plagiarism Analysis Results
![Plagiarism Results](assets/screenshot-plagiarism.png)

### AI Bias Detection
![Bias Analysis](assets/screenshot-bias.png)

---

## Features

### Plagiarism Detection
- Extracts text from uploaded PDFs (with robust fallbacks using PyMuPDF, pdfminer, and OCR)
- **Smart text normalization** to handle PDF extraction issues (concatenated words, missing spaces)
- **Hybrid section extraction** using Enhanced Regex + spaCy NLP running in parallel
- Splits content into four sections: Title, Abstract, Methodology, Conclusions
- **Parallel API searches** - All 4 academic databases queried simultaneously for fast results
- Searches **4 scholarly databases + Gemini AI fallback** (all 4 academic APIs are FREE and require no API key):

| Source | Database Size | API Key | Best For |
|--------|---------------|---------|----------|
| **CrossRef** | 130M+ works | Not required | All academic papers |
| **arXiv** | 2M+ papers | Not required | CS, Physics, Math |
| **OpenAlex** | 250M+ works | Not required | All disciplines |
| **Semantic Scholar** | 200M+ papers | Not required | AI/ML papers |
| **Gemini AI** | Academic LLM search | Required | Fallback when APIs return few results |

- Computes TF-IDF cosine similarity to estimate overlap
- **Similarity Classification:**

| Similarity | Category | Color | Meaning |
|------------|----------|-------|---------|
| **0–10%** | Low | Green | Mostly original content |
| **10–25%** | Moderate | Yellow | Some overlap detected |
| **>25%** | High | Red | Review recommended |

- Displays top matching sources with direct links
- Automatic retry with exponential backoff for rate-limited APIs

### AI Bias Analysis
Powered by Google's Gemini AI, detects:
- **Confirmation Bias**: Language assuming conclusions before evidence
- **Selection Bias**: Non-representative sampling indicators
- **Publication Bias**: Overly positive framing, suppressed negative results
- **Funding Bias**: Undisclosed conflicts of interest
- **Citation Bias**: Selective citing supporting predetermined views
- **Methodology Bias**: Flawed experimental design

**Bias Score Classification:**
| Score | Severity | Meaning |
|-------|----------|---------|
| 0-25 | Low | Excellent objectivity |
| 26-50 | Moderate | Some concerns present |
| 51-75 | High | Significant issues detected |
| 76-100 | Severe | Major credibility concerns |

Provides:
- Overall bias score (0-100)
- Detailed explanations for each detected bias
- Actionable suggestions for improvement
- Identified strengths in the paper

---

## Tech Stack

### Backend
- Python 3.9+
- FastAPI
- Google GenAI SDK (Gemini) + optional OpenRouter fallback (bias scoring)
- PDF Processing: PyMuPDF, pdfplumber, pdfminer.six, pytesseract
- NLP: spaCy (`en_core_web_sm`, optional — used alongside regex for section extraction)
- ML: scikit-learn, numpy, scipy

### Frontend
- React 18 (Vite)
- TypeScript
- Axios
- Modern dark theme UI

---

## How Section Extraction Works

The tool uses a **hybrid approach** combining Enhanced Regex and spaCy NLP, running **in parallel** for maximum accuracy and speed.

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    PDF Text Input                           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              ThreadPoolExecutor (Parallel)                  │
│  ┌─────────────────────┐     ┌─────────────────────┐       │
│  │   Enhanced Regex    │     │     spaCy NLP       │       │
│  │     (~0.01s)        │     │     (~0.3s)         │       │
│  │                     │     │                     │       │
│  │ • Section numbers   │     │ • Sentence bounds   │       │
│  │   (1., IV., A.)     │     │ • Header detection  │       │
│  │ • 20+ name variants │     │ • Linguistic        │       │
│  │ • ALL CAPS headers  │     │   patterns          │       │
│  └──────────┬──────────┘     └──────────┬──────────┘       │
│             └────────────┬───────────────┘                  │
│                          ▼                                  │
│              Smart Merge (Best Content)                     │
│         • Prefer longer extractions                         │
│         • Quality scoring                                   │
│         • Fallback to text slices                           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│     4 Sections: Title, Abstract, Methodology, Conclusions   │
└─────────────────────────────────────────────────────────────┘
```

### Section Name Detection

The Enhanced Regex now recognizes many naming variations:

| Section | Detected Names |
|---------|----------------|
| **Abstract** | "Abstract", "Summary" |
| **Methodology** | "Methodology", "Methods", "Proposed System", "Framework", "Architecture", "Implementation", "Experimental Setup", "Our Approach", "System Design", "Technical Approach" |
| **Conclusions** | "Conclusion", "Conclusions", "Discussion", "Summary", "Concluding Remarks", "Final Remarks" |

Plus section numbers: `1.`, `2.`, `I.`, `II.`, `IV.`, `A.`, `1.1`, etc.

### PDF Text Cleaning

The tool includes intelligent filtering for common PDF extraction issues:

**Truncated Word Detection:**
Words like `"bstract"` (abstract), `"tegrates"` (integrates), `"ternational"` (international) are automatically filtered from search queries.

**Concatenated Word Detection:**
Long garbage strings like `"minantsequencetransductionmodels"` (>15 characters) are filtered out.

---

## Performance Optimizations

### Parallel API Execution

All academic database searches run **simultaneously** instead of sequentially:

```
BEFORE (Sequential):
[CrossRef 3s] → [arXiv 2s] → [OpenAlex 2s] → [Semantic Scholar 4s]
Total: ~11 seconds per section × 4 sections = ~44+ seconds

AFTER (Parallel):
┌─────────────┐
│ CrossRef    │ ─┐
│ arXiv       │  │ All run simultaneously
│ OpenAlex    │  ├─→ ~3-4 seconds per section
│ Sem.Scholar │ ─┘
└─────────────┘
Total: ~4 seconds × 4 sections = ~16 seconds
```

### Performance Comparison

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Plagiarism check (4 sections, live APIs) | 10.92s (sequential sections) | 7.04s (parallel sections + pooling) | **1.55x faster** |
| API calls per section | Sequential | Parallel + `requests.Session` pooling | **4x concurrent** |
| Plagiarism + Bias (`/analyze`) | Sequential | Concurrent (`asyncio.gather`) | **Overlapped LLM + API I/O** |
| Section extraction | Basic regex | Hybrid (Regex + spaCy) | More accurate |
| Timeout per API | 15-20s | `(3s connect, 6s read)` | Faster failure recovery |

### Configuration

```python
# HTTP connection pooling & timeouts (plagiarism_checker.py)
HTTPAdapter(pool_connections=16, pool_maxsize=16)
API_TIMEOUT = (3, 6)  # (connect_timeout, read_timeout) in seconds

# Retry configuration
MAX_RETRIES = 3
RETRY_DELAY = 1  # seconds (exponential backoff: 1s, 2s)
SEMANTIC_SCHOLAR_WAIT = 4  # seconds for rate limit
```

---

## Repository Layout

```
backend/
  api.py                     # FastAPI server, POST /analyze endpoint
  requirements.txt           # Python dependencies
  .env                       # Environment variables (API keys)
  .env.example               # Environment template
  src/
    gemini_bias_analyzer.py  # Gemini AI bias detection
    plagiarism_checker.py    # Section extraction, similarity analysis
    text_extraction.py       # PDF text extraction (multi-method)
    integrations/
      ieee_explore.py        # Legacy IEEE Xplore helper (unused, not called in live analysis)

web/
  index.html                 # HTML entry point
  src/
    main.tsx                 # React entry
    ui/
      App.tsx                # Main application UI
      BiasAnalysisSection.tsx # Bias analysis results component
  vite.config.ts             # Vite configuration

assets/                      # Screenshots and images

tests/
  test_quality_assessor.py   # QualityAssessor unit tests
  test_plagiarism_and_api.py # Plagiarism pipeline & FastAPI endpoint tests

scripts/
  evaluate.py                # Reproducible arXiv + bias baseline evaluation

data/
  annotated/
    sample_annotations.csv   # Starter labeled bias dataset (40 sentences)
```

## Running Tests

Run the unit test suite (11 tests) from the repository root:

```bash
python -m unittest discover -s tests -v
```

## Evaluation Metrics

Reproducible evaluation via `python scripts/evaluate.py`:

* **Real arXiv PDF Pipeline (5 papers: `1706.03762`, `1810.04805`, `1512.03385`, `1412.6980`, `1502.03167`):**
  * **Section Extraction Coverage:** `19/20` (**95%**) — `Abstract` `5/5`, `Methodology` `5/5`, `Conclusions` `5/5`, `Title` `4/5`
  * **Abstract Retrieval `Recall@5`:** `1/5` (**20%**, `4.22s` avg per paper) — reflects keyword-only query extraction (`build_search_query`)
* **Bias Detection (`data/annotated/sample_annotations.csv`, 40 hand-annotated sentences):**
  * **Production `BiasAnalyzer` (`gemini-3.5-flash-lite`, `35/40` parsed; 5 JSON truncation errors):** **Accuracy `0.9714`**, **Macro-F1 `0.9713`**, **Cohen's $\kappa$ `0.9427`** (`Precision 0.9412`, `Recall 1.0000`; `14/16` exact bias-type match)
  * **TF-IDF + Logistic Regression Baseline (28 train / 12 test):** **Accuracy `0.5000`**, **Macro-F1 `0.4857`**

---

## Requirements

### Backend
- Python 3.9+
- Gemini API key (free tier available) - **Required for bias analysis and fallback search**

### Frontend
- Node.js 18+
- npm, pnpm, or yarn

---

## Setup & Run

### 1. Clone the Repository

```bash
git clone https://github.com/rk0802p/paper_bias_detection.git
cd paper_bias_detection
```

### 2. Configure Environment Variables

Copy the example environment file and add your API keys:

```bash
cd backend
cp .env.example .env
```

Edit `.env` with your keys:

```env
# Required for bias analysis (free tier available)
GEMINI_API_KEY=your_gemini_api_key_here

# Model selection - Gemini 2.5 Flash recommended
GEMINI_MODEL=gemini-2.5-flash

BIAS_ANALYSIS_ENABLED=true
```

**Available Gemini Models:**
| Model | Speed | Capability | Recommended For |
|-------|-------|------------|-----------------|
| `gemini-2.5-flash` | Fastest | High | Default choice |
| `gemini-2.0-flash` | Fast | High | Stable alternative |
| `gemini-1.5-pro` | Slower | Highest | Complex analysis |

**Get API Keys (Free):**
- Gemini API: https://aistudio.google.com/app/apikey

### 3. Start the Backend

```bash
cd backend

# Create virtual environment
python -m venv .venv

# Activate (macOS/Linux)
source .venv/bin/activate
# Activate (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy English model (for NLP-based section extraction)
python -m spacy download en_core_web_sm

# Start server
uvicorn api:app --reload --port 8000
```

The API will be available at `http://localhost:8000`

> **Note:** spaCy installation may take a few minutes as it compiles native extensions. The `en_core_web_sm` model is ~12MB.

### 4. Start the Frontend

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Deployment

### Quick Deploy to Production

**Ready to deploy?** We provide comprehensive guides for deploying your application:

📚 **[Complete Deployment Guide](DEPLOYMENT.md)** - Detailed step-by-step instructions

⚡ **[Quick Start Guide](DEPLOYMENT_QUICKSTART.md)** - Deploy in 5 minutes

### Recommended Stack
- **Backend**: Render Web Service ($7/month for Starter plan)
- **Frontend**: Vercel (Free tier)
- **Total Cost**: ~$7/month

### One-Click Deploy Options

**Deploy Backend to Render:**

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

Just connect your GitHub repo and Render will use the `render.yaml` configuration.

**Deploy Frontend to Vercel:**

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https://github.com/rk0802p/paper_bias_detection&root-directory=web&env=VITE_API_BASE&project-name=paper-bias-frontend)

### Deployment Checklist
- [ ] Backend deployed on Render
- [ ] Frontend deployed on Vercel
- [ ] Environment variables configured (`GEMINI_API_KEY`, `VITE_API_BASE`)
- [ ] CORS settings updated
- [ ] Test with real PDF upload
- [ ] Monitor logs for errors

For detailed instructions, see the [deployment guides](DEPLOYMENT.md).

---

## API Endpoints

### POST /analyze
Upload a PDF file for analysis.

**Request:**
- Content-Type: `multipart/form-data`
- Body: `file` (PDF file)

**Response:**
```json
{
  "plagiarism": {
    "overall_percent": 14.9,
    "overall_category": "Low similarity",
    "sections": {
      "Title": { "best_similarity_percent": 0, "matches": [] },
      "Abstract": { "best_similarity_percent": 32.9, "matches": [...] },
      "Methodology": { "best_similarity_percent": 0, "matches": [] },
      "Conclusions": { "best_similarity_percent": 2.0, "matches": [...] }
    }
  },
  "bias_analysis": {
    "overall_score": 85,
    "severity": "high",
    "summary": "The paper proposes an interesting framework but suffers from significant methodological and reporting biases.",
    "biases": [...],
    "strengths": [...]
  }
}
```

### GET /health
Health check endpoint.

---

## Comparison with Industry Leaders

### vs Turnitin
| Feature | Turnitin | This Tool |
|---------|----------|-----------|
| Pricing Model | Institutional licensing only | Free & Open Source |
| Individual Access | No | Yes |
| Bias Detection | No | Yes |
| Self-Hosted | No | Yes |
| Open Source | No | Yes |
| AI Suggestions | No | Yes |

### vs iThenticate
| Feature | iThenticate | This Tool |
|---------|-------------|-----------|
| Pricing Model | Commercial pay-per-document | Free & Open Source |
| Bias Detection | No | Yes |
| Real-time Analysis | No | Yes |
| Section Analysis | No | Yes |
| Improvement Tips | No | Yes |

### vs Grammarly
| Feature | Grammarly | This Tool |
|---------|-----------|-----------|
| Academic Focus | Limited | Full |
| Scholarly Databases | ProQuest only | 4 Scholarly APIs (CrossRef, arXiv, OpenAlex, Semantic Scholar) + Gemini AI |
| Bias Detection | No | Yes |
| Self-Hosted | No | Yes |
| Research Integrity | Grammar focus | Plagiarism + Bias |

---

## Use Cases

- **Students**: Check papers before submission without institutional access
- **Researchers**: Verify originality and identify potential bias before peer review
- **Institutions**: Self-hosted solution with complete data privacy
- **Journals**: Pre-screen submissions for integrity issues

---

## Notes & Limitations

- Similarity scores are approximate signals for manual review, not legal plagiarism determinations
- Bias analysis quality depends on Gemini AI model and API availability
- For scanned/image PDFs, OCR support requires tesseract installed on the system
- All 4 primary academic search APIs (CrossRef, arXiv, OpenAlex, Semantic Scholar) work without API keys
- Gemini API key is required for bias analysis and fallback paper search

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
