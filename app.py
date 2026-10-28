"""
app.py - the Streamlit web interface.

Run it with:   streamlit run app.py

This file only handles what the user SEES and CLICKS.
All the real work is done by functions in recommender.py.
"""

import streamlit as st

import recommender as rec

st.set_page_config(page_title="AI Course Recommender", page_icon="🎓", layout="wide")


# ---------------------------------------------------------------------------
# Load everything once and cache it.
# Streamlit re-runs this whole file on every click. @st.cache_resource makes
# sure the model, data and embeddings are loaded only ONCE, so the app is fast.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading AI model and courses (first run takes a minute)...")
def load_everything():
    courses = rec.load_courses()
    roles = rec.load_roles()
    descriptions = rec.load_skill_descriptions()
    model = rec.load_model()
    embeddings = rec.get_course_embeddings(model, courses)
    return courses, roles, descriptions, model, embeddings


courses, roles, descriptions, model, embeddings = load_everything()


def show_course(row, show_reason=True):
    """Draw one course as a small card."""
    with st.container(border=True):
        st.markdown(f"**[{row.title}]({row.url})**")
        rating = f"⭐ {row.rating:.1f}" if row.rating > 0 else "⭐ not rated"
        st.caption(f"{row.organization} · {row.level} · {rating} · match {row.score:.0%}")
        if show_reason:
            st.write(f"💡 {row.reason}")


# ---------------------------------------------------------------------------
# Sidebar: filters that apply to both tabs
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")
levels = st.sidebar.multiselect(
    "Course level", rec.LEVELS, default=rec.LEVELS)
min_rating = st.sidebar.slider("Minimum rating", 0.0, 5.0, 0.0, 0.1,
                               help="Courses without a rating count as 0.")
per_skill = st.sidebar.slider("Courses per missing skill", 1, 5, 2)
st.sidebar.caption(f"{len(courses)} courses loaded")

st.title("🎓 AI Course Recommender")
st.write("Find the skills you're missing for your dream role and get a step-by-step learning path.")

tab_gap, tab_search = st.tabs(["🧭 Skill Gap & Learning Path", "🔍 Search by Goal"])

# ---------------------------------------------------------------------------
# Tab 1: Skill-gap analysis + recommendations + learning path
# ---------------------------------------------------------------------------
with tab_gap:
    role = st.selectbox("1. Choose your target role", list(roles))
    my_skills = st.multiselect("2. Select the skills you already have", rec.all_skills(roles))

    have, partial, missing = rec.skill_gap(roles[role], my_skills, model, descriptions)
    partial_skills = [skill for skill, _ in partial]

    # Show progress towards the role. A partially covered skill counts as half.
    total = len(roles[role])
    st.subheader(f"Your skill match for {role}")
    st.progress((len(have) + 0.5 * len(partial)) / total,
                text=f"You have {len(have)} of {total} required skills"
                     + (f" (+{len(partial)} partially covered)" if partial else ""))

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### ✅ Skills you have")
        st.write(", ".join(have) if have else "None yet - that's okay, everyone starts somewhere!")
    with col2:
        st.markdown("#### 🟡 Partially covered")
        if partial:
            for skill, related in partial:
                st.write(f"**{skill}** (related to your {related})")
        else:
            st.write("None")
    with col3:
        st.markdown("#### ❌ Skills you're missing")
        st.write(", ".join(missing) if missing else "None! 🎉")

    if missing or partial:
        recs, not_covered = rec.recommend_for_skills(
            missing, courses, embeddings, model,
            top_n=per_skill, levels=levels, min_rating=min_rating,
            partial_skills=partial_skills)

        st.subheader("📚 Your learning path")
        st.caption("Ordered Beginner → Intermediate → Advanced. Within each stage: "
                   "missing skills first, then partially covered ones, in prerequisite order. "
                   "Courses marked 'All Levels' are placed by prerequisite order.")

        if recs.empty:
            st.info("No courses match your filters. Try lowering the minimum rating.")

        # Show courses grouped by stage, in learning order
        path = rec.learning_path(recs, roles[role], partial_skills)
        step = 1
        for stage in rec.PATH_LEVELS:
            stage_courses = path[path["stage"] == stage]
            if stage_courses.empty:
                continue
            st.markdown(f"##### {stage}")
            for row in stage_courses.itertuples():
                st.markdown(f"**Step {step}**")
                show_course(row)
                step += 1

        if not_covered:
            st.warning("No good course found for: " + ", ".join(not_covered)
                       + ". Try relaxing the filters - or the dataset may not cover this skill yet.")

# ---------------------------------------------------------------------------
# Tab 2: Semantic search
# ---------------------------------------------------------------------------
with tab_search:
    query = st.text_input("Describe what you want to learn, in your own words",
                          placeholder="e.g. I want to build chatbots")
    n_results = st.slider("Number of results", 3, 15, 5)

    if query:
        # Only courses with at least a 45% match come back (see semantic_search).
        results = rec.semantic_search(query, courses, embeddings, model,
                                      top_n=n_results, levels=levels, min_rating=min_rating)
        found = len(results)

        if found == 0:
            st.info("No strong matches found for that goal. Try describing it differently, "
                    "or check the filters in the sidebar. Some example searches:\n"
                    "- I want to build a chatbot\n"
                    "- learn data analysis\n"
                    "- become a web developer\n"
                    "- protect computers from hackers")
        elif found < n_results:
            match_word = "match" if found == 1 else "matches"
            st.info(f"Only {found} strong {match_word} found. "
                       "Try different words or a broader goal.")

        for row in results.itertuples():
            show_course(row, show_reason=False)
