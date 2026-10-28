# 🎓 AI-Powered Course Recommender System

An AI app that finds the skills you're missing for a target career and recommends
Coursera courses to fill those gaps, arranged as a step-by-step
**Beginner → Intermediate → Advanced** learning path.

## 📌 Problem Statement

Students know the job they want (e.g. *Data Scientist*) but not **which skills they're missing**
or **which courses to take, in what order**. Online platforms have thousands of courses,
and keyword search fails when you don't know the right words (searching "build chatbots"
won't find a course that only says "conversational AI").

This project solves that with **skill-gap analysis** + **semantic (meaning-based) search**
using Sentence-BERT.

## ✨ Features

| Feature | What it does |
|---|---|
| 🧭 **Skill-gap analysis** | Pick a target role and your current skills → see skills you have ✅, skills **partially covered** by related skills you know 🟡 (e.g. *Mathematics for ML* → *Linear Algebra*), and skills you're missing ❌ |
| 📚 **Course recommendations** | Top courses for each missing or partial skill, with a reason: *"Recommended because you're missing: SQL"* or *"…you can strengthen: Linear Algebra"* |
| 🪜 **Learning path** | Courses as numbered steps under Beginner → Intermediate → Advanced, following each role's prerequisite order (e.g. Python before Machine Learning before MLOps) |
| 🔍 **Search by goal** | Type a goal in plain English (*"build a chatbot"*) → courses that match by **meaning**. Only courses with at least a 45% match are shown, with a helpful note when few or none match |
| 🎚️ **Filters** | Filter by course level and minimum rating |

## 🛠️ Tech Stack

- **Python** – main language
- **Pandas** – loading and cleaning the dataset
- **Sentence-Transformers** (Sentence-BERT, model `all-MiniLM-L6-v2`) – turns text into embeddings
- **NumPy** – cosine similarity calculations
- **Streamlit** – web interface

## ⚙️ How It Works

1. **Load the data.** Read the Coursera dataset plus 15 extra NLP / chatbot / LLM courses,
   remove duplicates and non-English courses, and fix missing levels and ratings (167 courses in total).
2. **Turn courses into embeddings.** Sentence-BERT converts each course (title + category + description)
   into 384 numbers that capture its *meaning*. These are saved to a cache file so the app starts fast.
3. **Find the skill gap.** Compare the role's skills (`roles.json`) with yours:
   - same name → ✅ **have**
   - a skill you know is similar in meaning (≥ 40%, compared using the one-line descriptions in `skills.json`) → 🟡 **partially covered**
   - otherwise → ❌ **missing**
4. **Recommend courses.** For each missing or partial skill, compare `"Learn <skill>"` with every course
   using **cosine similarity**, then add a bonus:
   - **+0.30** if the skill is the **main topic** of the title (the part before "for": *"**SQL** for Data Science"*),
   - **+0.15** if the skill is only mentioned in the text.

   If any course scores **≥ 70%**, the weaker ones are skipped; otherwise matches down to 45% are shown.
5. **Build the learning path.** Sort the courses by:
   1. stage: Beginner → Intermediate → Advanced
      (courses marked "All Levels" go to Beginner if their skill is in the first half of the role's list, otherwise Intermediate),
   2. fully missing skills before partially covered ones,
   3. **prerequisite order**: the order of skills in the role's list in `roles.json`,
   4. match score, to break ties.
6. **Search by goal.** Embed the user's sentence, compare it with every course, and show the closest ones above 45%.

```
Role + your skills ─► Skill gap ─► Missing skills ─► Embeddings ─► Cosine similarity ─► Top courses ─► Learning path
```

## 📊 Evaluation (Precision@5)

I hand-labelled **10 test queries** with the courses that are truly relevant (labels written
*before* running the model), then measured how many of the top 5 results are relevant.
As a baseline, I compared against a simple **keyword search** (counts matching words).

Run it yourself: `python evaluate.py`

| Query | Semantic P@5 | App P@5 (45% min) | Keyword P@5 |
|---|---|---|---|
| I want to build chatbots | 0.80 | 0.60 | 0.60 |
| learn SQL and work with databases | 0.60 | 0.60 | 0.40 |
| become a front-end web developer | 0.60 | 0.60 | 0.60 |
| learn Python programming from scratch | 0.80 | 0.80 | 0.40 |
| analyze data in Excel spreadsheets | 1.00 | 1.00 | 0.40 |
| machine learning and artificial intelligence | 1.00 | 1.00 | 0.80 |
| protect computer systems from hackers and cyber attacks | 1.00 | 1.00 | 1.00 |
| statistics and probability for data analysis | 0.80 | 0.40 | 0.40 |
| make charts and dashboards to visualize data | 0.40 | 0.40 | 0.40 |
| deploy and manage applications in the cloud | 0.60 | 0.40 | 0.20 |
| **Average** | **0.76** | **0.68** | **0.52** |

**Result:** semantic search ranks relevant courses better than keyword search: **0.76 vs 0.52 precision@5**.

- **Semantic** = pure ranking quality of the top 5.
- **App (45% min)** = what the app actually shows. Hiding weak matches means users see fewer
  wrong courses, but sometimes a relevant course scoring just under 45% is hidden too
  (e.g. *Experimentation for Improvement* for the statistics query), and an empty slot counts as a miss.

### Limitations
- The dataset is small and light on some topics, so some skills (e.g. React) have no good match.
  The app says so instead of showing irrelevant courses.
- About 1 in 6 courses has no level listed ("All Levels"), and only 3% are Advanced.
- The 10 test queries were labelled by one person, so the evaluation is small.

## 🖼️ Screenshots

**1. Skill-gap analysis.** Pick a role and your skills; see what you have, what's partially covered, and what's missing.

![Skill-gap analysis for ML Engineer](screenshots/skill_gap.png)

**2. Learning path.** Recommended courses as numbered steps, each with a reason.

![Learning path with numbered steps](screenshots/learning_path.png)

**3. Search by goal.** Plain-English search that matches by meaning, showing only strong matches.

![Search results for "I want to build chatbots"](screenshots/search.png)

## 📁 Project Structure

```
recommendation system/
├── app.py                 # Streamlit interface (what the user sees)
├── recommender.py         # All the logic: data, embeddings, skill gap, recommendations
├── evaluate.py            # Precision@5 evaluation
├── requirements.txt       # Python libraries needed
└── data/
    ├── coursera_courses.csv     # Original Coursera dataset
    ├── extra_courses.csv        # 15 real Coursera courses on NLP, chatbots and LLMs (added by hand)
    ├── roles.json               # Role → required skills, in prerequisite order
    ├── skills.json              # Skill → one-line description (used for partial matches)
    └── course_embeddings.npz    # Embeddings cache (created automatically, not committed)
```

**Add a new role:** open `data/roles.json` and add a line like
`"Cloud Engineer": ["Python", "Git", "Cloud Computing"]`. No code changes needed.
**List the skills in prerequisite order** (what to learn first goes first). The learning path uses this order.
If you use a brand-new skill, also add a one-line description of it to `data/skills.json`.

**Add more courses:** add rows to `data/extra_courses.csv` (same columns). The embeddings
are recomputed automatically the next time the app starts.

## ▶️ How to Run (Windows)

```powershell
# 1. Go to the project folder
cd "C:\Users\<you>\recommendation system"

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install libraries (takes a few minutes the first time)
pip install -r requirements.txt

# 4. Start the app - it opens in your browser at http://localhost:8501
streamlit run app.py

# (Optional) Run the evaluation
python evaluate.py
```

> After changing `recommender.py` or the data files, stop the app (Ctrl + C) and start it again.
> Refreshing the browser is not enough.

## 🚀 Deploy on Streamlit Community Cloud (free)

1. Push this folder to a **public GitHub repository** (`.gitignore` already leaves out `.venv` and cache files).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** → choose your repo, branch `main`, main file `app.py`.
4. Click **Deploy**. In a few minutes you get a public link like `https://your-app.streamlit.app`.

The first start on the cloud takes a little longer because it downloads the model and creates the embeddings.
