"""
recommender.py - all the "brain" logic of the Course Recommender.

This file has NO user-interface code. It only:
  1. loads and cleans the course data
  2. turns course descriptions into embeddings (lists of numbers)
  3. finds skill gaps, recommends courses and builds a learning path

Keeping logic separate from the interface (app.py) makes the code
easier to test, explain and reuse.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Settings (all in one place so they are easy to change)
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
COURSES_FILE = DATA_DIR / "coursera_courses.csv"
# Extra real Coursera courses on NLP, chatbots and LLMs, added by hand because
# the original dataset has very few. Same columns as the main CSV.
EXTRA_COURSES_FILE = DATA_DIR / "extra_courses.csv"
ROLES_FILE = DATA_DIR / "roles.json"
SKILLS_FILE = DATA_DIR / "skills.json"  # short description of each skill
EMBEDDINGS_FILE = DATA_DIR / "course_embeddings.npz"  # cache file, created automatically

# A small, fast Sentence-BERT model (about 80 MB). Good quality for its size.
MODEL_NAME = "all-MiniLM-L6-v2"

# Course levels found in the data (used by the level filter).
# "All Levels" means the dataset did not say.
LEVELS = ["Beginner", "All Levels", "Intermediate", "Advanced"]

# The three stages of the learning path. "All Levels" courses are placed
# into one of these using the role's prerequisite order (see learning_path).
PATH_LEVELS = ["Beginner", "Intermediate", "Advanced"]

# If a course's score is below this, it is not a good enough match to show -
# both for skill recommendations and for search. Without this we would show
# irrelevant courses for skills or goals the dataset doesn't cover well.
MIN_MATCH_SCORE = 0.45

# Small bonus added when the exact skill word appears in the course text.
# Meaning-based matching is great, but an exact mention of "SQL" is a strong signal too.
KEYWORD_BONUS = 0.15

# Bigger bonus (used instead of the one above) when the skill is the MAIN TOPIC
# of the course title, e.g. "SQL" in "SQL for Data Science". This keeps
# "Mathematics for Machine Learning" from winning for the skill "Machine Learning".
MAIN_TOPIC_BONUS = 0.30

# If at least one course scores this high for a skill, it is a strong match,
# so we skip the weaker courses (below this score) for that skill.
STRONG_MATCH_SCORE = 0.70

# If a skill you have is at least this similar to a required skill, we count
# the required skill as "partially covered" (e.g. knowing "Mathematics for
# Machine Learning" partially covers "Linear Algebra"). Chosen by checking the
# similarity of every pair of skills: related pairs score above 0.40, unrelated below.
PARTIAL_MATCH_SCORE = 0.40


# ---------------------------------------------------------------------------
# 1. Loading data
# ---------------------------------------------------------------------------
def load_courses(path=COURSES_FILE, extra_path=EXTRA_COURSES_FILE):
    """Read the Coursera CSV (plus the extra courses) and clean it."""
    df = pd.read_csv(path)

    # Add the extra courses at the end, if that file exists.
    if extra_path.exists():
        df = pd.concat([df, pd.read_csv(extra_path)], ignore_index=True)

    # Keep only the columns we need and give them short, friendly names.
    df = df.rename(columns={
        "associated-university-institution-company": "organization",
        "category-subject-area": "category",
    })
    df = df[["title", "organization", "category", "description",
             "level", "rating", "language", "url"]]

    # The dataset uses "-" to mean "missing". Replace it with a real empty value.
    df = df.replace("-", np.nan)

    # Drop rows without a title or description - we can't recommend those.
    df = df.dropna(subset=["title", "description"])

    # Our embedding model understands English best, so keep English courses only.
    df = df[df["language"].fillna("").str.contains("English")]

    # The CSV contains the same course several times. Keep only one copy.
    df = df.drop_duplicates(subset="title")

    # "Beginner Level" -> "Beginner". Missing level -> "All Levels".
    df["level"] = df["level"].str.replace(" Level", "").fillna("All Levels")

    # Ratings are text like "4.8". Convert to numbers; missing rating -> 0.
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0.0)

    df["organization"] = df["organization"].fillna("Unknown")
    df["category"] = df["category"].fillna("General")

    # Reset the row numbers to 0, 1, 2, ... so row i matches embedding i.
    return df.reset_index(drop=True)


def load_roles(path=ROLES_FILE):
    """Read roles.json: a dictionary like {"Data Analyst": ["SQL", "Excel", ...]}."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_skill_descriptions(path=SKILLS_FILE):
    """
    Read skills.json: {"Linear Algebra": "linear algebra: vectors, matrices, ...", ...}.
    A bare name like "SQL" is too short for the model to understand well;
    a one-line description tells it what the skill actually covers.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def all_skills(roles):
    """Every unique skill mentioned in any role, sorted A-Z (used for the skill picker)."""
    return sorted({skill for skills in roles.values() for skill in skills})


# ---------------------------------------------------------------------------
# 2. Embeddings
# ---------------------------------------------------------------------------
def load_model():
    """Download (first time only) and load the Sentence-BERT model."""
    return SentenceTransformer(MODEL_NAME)


def course_texts(df):
    """
    The text we give the model for each course.
    Title + category + description together describe what the course teaches.
    """
    return (df["title"] + ". " + df["category"] + ". " + df["description"]).tolist()


def get_course_embeddings(model, df, cache_file=EMBEDDINGS_FILE):
    """
    Turn every course into an embedding (a vector of 384 numbers).

    This is the slowest step, so we save the result to a file. Next time we
    simply load the file instead of recomputing. We also save the course texts
    so we can detect if any course was added or changed (then we recompute).
    """
    texts = np.array(course_texts(df))

    if cache_file.exists():
        cached = np.load(cache_file)
        if "texts" in cached and np.array_equal(cached["texts"], texts):
            return cached["embeddings"]

    embeddings = model.encode(texts.tolist(), show_progress_bar=True)
    np.savez(cache_file, embeddings=embeddings, texts=texts)
    return embeddings


def cosine_similarity(query_vector, matrix):
    """
    How similar is the query to each row of the matrix? Returns one score per row.

    cosine = (A . B) / (|A| * |B|)
    1.0 = same meaning, 0 = unrelated. We compute it for all courses at once.
    """
    dot_products = matrix @ query_vector
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
    return dot_products / lengths


# ---------------------------------------------------------------------------
# 3. Features
# ---------------------------------------------------------------------------
def skill_gap(role_skills, user_skills, model, descriptions):
    """
    Compare the skills a role needs with the skills the user has.

    Returns three lists:
      have    - exact matches, e.g. you selected "Python" and the role needs "Python"
      partial - (needed skill, your related skill) pairs, e.g.
                ("Linear Algebra", "Mathematics for Machine Learning")
      missing - skills with no exact or related match

    Step 1 checks exact names (ignoring upper/lower case).
    Step 2 uses Sentence-BERT to compare the skill DESCRIPTIONS of everything
    still missing against the skills you have.
    """
    user_lower = {s.strip().lower() for s in user_skills}
    have = [s for s in role_skills if s.lower() in user_lower]
    not_exact = [s for s in role_skills if s.lower() not in user_lower]

    # Nothing to compare against -> everything left is simply missing.
    if not user_skills or not not_exact:
        return have, [], not_exact

    # Skills without a description in skills.json just use their name.
    def describe(skill):
        return descriptions.get(skill, skill)

    user_vectors = model.encode([describe(s) for s in user_skills])
    needed_vectors = model.encode([describe(s) for s in not_exact])

    partial, missing = [], []
    for skill, vector in zip(not_exact, needed_vectors):
        # How similar is this needed skill to each skill the user has?
        scores = cosine_similarity(vector, user_vectors)
        best = scores.argmax()
        if scores[best] >= PARTIAL_MATCH_SCORE:
            partial.append((skill, user_skills[best]))
        else:
            missing.append(skill)
    return have, partial, missing


def filter_courses(df, levels=None, min_rating=0.0):
    """Return a True/False mask of courses that pass the level and rating filters."""
    mask = df["rating"] >= min_rating
    if levels:
        mask &= df["level"].isin(levels)
    return mask.to_numpy()


def mentions(text, skill):
    """
    True if the skill appears as a whole word in the text.
    'Excel' matches "excel" but not "excellent"; 'Databases' also matches "database".
    """
    word = skill.lower()
    if word.endswith("s") and len(word) > 4:   # simple plural -> singular (but keep "CSS")
        word = word[:-1]
    return re.search(r"\b" + re.escape(word) + r"s?\b", text.lower()) is not None


def main_topic(title):
    """
    The main topic of a course title is the part before " for ".
    "Mathematics for Machine Learning" -> "mathematics" (Machine Learning is the audience)
    "SQL for Data Science"             -> "sql"
    "Crash Course on Python"           -> the whole title (no " for ")
    """
    return title.lower().split(" for ")[0]


def make_reason(skills, partial_skills):
    """Build the explanation shown under each course."""
    missing = [s for s in skills if s not in partial_skills]
    strengthen = [s for s in skills if s in partial_skills]
    parts = []
    if missing:
        parts.append("you're missing: " + ", ".join(missing))
    if strengthen:
        parts.append("you can strengthen: " + ", ".join(strengthen))
    return "Recommended because " + " and ".join(parts)


def recommend_for_skills(missing_skills, df, embeddings, model,
                         top_n=3, levels=None, min_rating=0.0, partial_skills=()):
    """
    For each missing skill (and each partially covered skill), find the
    top_n best matching courses.

    Score = cosine similarity (meaning)
            + a big bonus if the skill is the main topic of the title,
              or a small bonus if the skill is only mentioned in the text.
    If one course helps with several skills, we show it once and list
    all those skills in the reason.

    Returns (recommendations DataFrame, list of skills with no good course).
    """
    allowed = filter_courses(df, levels, min_rating)
    texts = course_texts(df)
    topics = [main_topic(t) for t in df["title"]]
    picked = {}            # course row number -> {"skills": [...], "score": best score}
    not_covered = []

    def bonus_for(topic, text, skill):
        if mentions(topic, skill):
            return MAIN_TOPIC_BONUS     # the course is ABOUT this skill
        if mentions(text, skill):
            return KEYWORD_BONUS        # the course only mentions it
        return 0.0

    for skill in list(missing_skills) + list(partial_skills):
        # Turn the skill into a short sentence, then into an embedding.
        query_vector = model.encode(f"Learn {skill}")
        scores = cosine_similarity(query_vector, embeddings)

        # Add the main-topic / keyword bonus, capped at 1.0 (= 100% match).
        bonus = np.array([bonus_for(tp, tx, skill) for tp, tx in zip(topics, texts)])
        scores = np.minimum(scores + bonus, 1.0)

        # Hide courses removed by the filters, then sort best-first.
        scores[~allowed] = -1
        best_rows = np.argsort(scores)[::-1][:top_n]
        best_rows = [i for i in best_rows if scores[i] >= MIN_MATCH_SCORE]

        # If the best course is a strong match, drop the weaker ones.
        if best_rows and scores[best_rows[0]] >= STRONG_MATCH_SCORE:
            best_rows = [i for i in best_rows if scores[i] >= STRONG_MATCH_SCORE]

        if not best_rows:
            not_covered.append(skill)

        for i in best_rows:
            entry = picked.setdefault(i, {"skills": [], "score": 0.0})
            entry["skills"].append(skill)
            entry["score"] = max(entry["score"], float(scores[i]))

    # Build a table of the chosen courses with a human-readable reason.
    recs = df.loc[list(picked)].copy()
    recs["skills_covered"] = [picked[i]["skills"] for i in picked]
    recs["score"] = [picked[i]["score"] for i in picked]
    recs["reason"] = [make_reason(s, partial_skills) for s in recs["skills_covered"]]
    return recs, not_covered


def learning_path(recs, skill_order, partial_skills=()):
    """
    Put recommended courses in learning order. We sort by four things,
    in this priority:
      1. Stage: Beginner -> Intermediate -> Advanced
      2. Fully missing skills before partially covered ones
         (fill the real gaps first, polish related skills later)
      3. Prerequisite order: the position of the skill in the role's list
         in roles.json (e.g. Python before Machine Learning before MLOps)
      4. Best match score, to break any remaining ties

    skill_order is the role's skill list from roles.json.
    Adds a "stage" column saying where each course goes in the path.
    """
    recs = recs.copy()
    position = {skill: i for i, skill in enumerate(skill_order)}

    # A course can teach several skills; use the earliest one in the order.
    # Skills not in the list go last.
    recs["prereq_rank"] = [min(position.get(s, len(position)) for s in skills)
                           for skills in recs["skills_covered"]]

    # Courses with a known level keep it. "All Levels" courses are placed by
    # prerequisite order: skills in the first half of the role's list ->
    # Beginner, second half -> Intermediate. Never Advanced, because
    # "All Levels" means a beginner can take the course.
    def stage(level, rank):
        if level in PATH_LEVELS:
            return level
        return "Beginner" if rank < len(skill_order) / 2 else "Intermediate"

    recs["stage"] = [stage(lv, r) for lv, r in zip(recs["level"], recs["prereq_rank"])]
    recs["stage_rank"] = recs["stage"].map(PATH_LEVELS.index)

    # True if the course ONLY strengthens partially covered skills.
    # (False sorts before True, so fully missing skills come first.)
    recs["only_partial"] = [all(s in partial_skills for s in skills)
                            for skills in recs["skills_covered"]]

    return recs.sort_values(["stage_rank", "only_partial", "prereq_rank", "score"],
                            ascending=[True, True, True, False])


def semantic_search(query, df, embeddings, model, top_n=5, levels=None, min_rating=0.0,
                    min_score=MIN_MATCH_SCORE):
    """
    Find courses whose MEANING is closest to a free-text goal,
    e.g. "I want to build chatbots" -> NLP and chatbot courses,
    even if the words don't match exactly.

    Only courses with at least min_score (default 45%) are returned, so the
    result can have fewer than top_n courses - or none.
    """
    query_vector = model.encode(query)
    scores = cosine_similarity(query_vector, embeddings)
    scores[~filter_courses(df, levels, min_rating)] = -1

    best_rows = np.argsort(scores)[::-1][:top_n]
    results = df.loc[best_rows].copy()
    results["score"] = scores[best_rows]
    return results[results["score"] >= min_score]
