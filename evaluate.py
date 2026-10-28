"""
evaluate.py - measures how good the semantic search is, using precision@5.

Run it with:   python evaluate.py

How it works:
  - Each test case is a query + a list of courses a human marked as relevant.
  - We take the top 5 courses the system returns.
  - precision@5 = (how many of those 5 are relevant) / 5

We also run a simple KEYWORD search (counts matching words) as a baseline,
so we can see whether meaning-based search actually helps.
"""

import re

import numpy as np

import recommender as rec

# Hand-labelled test cases: query -> courses that are truly relevant.
# Labels were written by reading course titles/descriptions BEFORE running the model.
TEST_CASES = {
    # Relevant = courses about chatbots, conversational AI, LLMs or NLP.
    "I want to build chatbots": [
        "Building AI Powered Chatbots Without Programming",
        "Natural Language Processing Specialization",
        "AI Fundamentals for Non-Data Scientists",
        "Build and Deploy Chatbots Using IBM Watson Assistant",
        "Basics of Chatbots with Machine Learning & Python",
        "Generative AI with Large Language Models",
        "Introduction to Large Language Models",
        "Natural Language Processing with Classification and Vector Spaces",
        "Natural Language Processing with Probabilistic Models",
        "Natural Language Processing with Sequence Models",
        "Natural Language Processing with Attention Models",
        "Natural Language Processing in TensorFlow",
        "Sequence Models",
    ],
    "learn SQL and work with databases": [
        "SQL for Data Science",
        "Excel to MySQL: Analytic Techniques for Business Specialization",
        "Data Science Fundamentals with Python and SQL Specialization",
        "Amazon DynamoDB: Building NoSQL Database-Driven Applications",
        "Building Database Applications in PHP",
        "Meta Back-End Developer Professional Certificate",
        "IBM Data Analyst Professional Certificate",
        "IBM Data Science Professional Certificate",
        "Google Data Analytics Professional Certificate",
    ],
    "become a front-end web developer": [
        "HTML, CSS, and Javascript for Web Developers",
        "Web Design for Everybody: Basics of Web Development & Coding Specialization",
        "Meta Front-End Developer Professional Certificate",
        "Programming Foundations with JavaScript, HTML and CSS",
        "IBM Full Stack Software Developer Professional Certificate",
        "Web Design: Wireframes to Prototypes",
        "Introduction to UI Design",
    ],
    "learn Python programming from scratch": [
        "Crash Course on Python",
        "Programming for Everybody (Getting Started with Python)",
        "Google IT Automation with Python Professional Certificate",
        "Using Python to Interact with the Operating System",
        "Applied Data Science with Python Specialization",
        "Data Science Fundamentals with Python and SQL Specialization",
    ],
    "analyze data in Excel spreadsheets": [
        "Excel Basics for Data Analysis",
        "Excel Skills for Business: Essentials",
        "Excel Skills for Business: Intermediate I",
        "Excel Fundamentals for Data Analysis",
        "Data Visualization in Excel",
        "Excel to MySQL: Analytic Techniques for Business Specialization",
        "Excel/VBA for Creative Problem Solving, Part 1",
        "Excel/VBA for Creative Problem Solving, Part 2",
        "IBM Data Analyst Professional Certificate",
    ],
    "machine learning and artificial intelligence": [
        "Mathematics for Machine Learning Specialization",
        "Machine Learning Engineering for Production (MLOps) Specialization",
        "Natural Language Processing Specialization",
        "AI Fundamentals for Non-Data Scientists",
        "Building AI Powered Chatbots Without Programming",
        "IBM Data Science Professional Certificate",
        "Applied Data Science with Python Specialization",
        "Data Science Specialization",
        # From data/extra_courses.csv - all are AI courses
        "Generative AI with Large Language Models",
        "Natural Language Processing with Classification and Vector Spaces",
        "Natural Language Processing with Probabilistic Models",
        "Natural Language Processing with Sequence Models",
        "Natural Language Processing with Attention Models",
        "Generative AI for Everyone",
        "Prompt Engineering for ChatGPT",
        "Introduction to Generative AI",
        "Introduction to Large Language Models",
        "Natural Language Processing in TensorFlow",
        "Sequence Models",
        "Generative AI: Introduction and Applications",
        "Introduction to Artificial Intelligence (AI)",
        "Build and Deploy Chatbots Using IBM Watson Assistant",
        "Basics of Chatbots with Machine Learning & Python",
    ],
    "protect computer systems from hackers and cyber attacks": [
        "Introduction to Cyber Security Specialization",
        "Fundamentals of Computer Network Security Specialization",
        "Computer Security and Systems Management Specialization",
        "(ISC)² Systems Security Certified Practitioner (SSCP)",
        "Palo Alto Networks Cybersecurity Professional Certificate",
        "Enterprise System Management and Security",
        "IT Fundamentals for Cybersecurity Specialization",
        "Cybersecurity: Developing a Program for Your Business Specialization",
        "Cybersecurity for Business Specialization",
        "Cybersecurity Specialization",
    ],
    "statistics and probability for data analysis": [
        "Advanced Statistics for Data Science Specialization",
        "Introduction to Probability and Data with R",
        "Experimentation for Improvement",
        "Quantitative Methods",
        "Data Science Specialization",
        "Data Science: Foundations using R Specialization",
    ],
    "make charts and dashboards to visualize data": [
        "Share Data Through the Art of Visualization",
        "Data Visualization in Excel",
        "Google Data Analytics Professional Certificate",
        "IBM Data Analyst Professional Certificate",
        "Applied Data Science with Python Specialization",
    ],
    "deploy and manage applications in the cloud": [
        "AWS Cloud Technical Essentials",
        "Cloud Application Development Foundations Specialization",
        "Architecting with Google Kubernetes Engine Specialization",
        "Architecting with Google Compute Engine Specialization",
        "Oracle Cloud Infrastructure Foundations",
        "Preparing for Google Cloud Certification: Cloud DevOps Engineer Professional Certificate",
        "Preparing for Google Cloud Certification: Cloud Architect Professional Certificate",
        "Hybrid Cloud Service Mesh with Anthos",
        "IBM Full Stack Software Developer Professional Certificate",
        "Site Reliability Engineering: Measuring and Managing Reliability",
        "Continuous Delivery & DevOps",
        "IBM DevOps and Software Engineering Professional Certificate",
    ],
}

K = 5
STOP_WORDS = {"i", "want", "to", "a", "and", "the", "in", "for", "from", "with", "learn", "make"}


def precision_at_k(recommended, relevant, k=K):
    """Fraction of the top-k recommendations that are relevant."""
    hits = sum(1 for title in recommended[:k] if title in relevant)
    return hits / k


def keyword_search(query, df, top_n=K):
    """Baseline: score = how many query words appear in the course text."""
    words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOP_WORDS]
    texts = [t.lower() for t in rec.course_texts(df)]
    scores = np.array([sum(w in t for w in words) for t in texts])
    return df["title"].to_numpy()[np.argsort(-scores, kind="stable")[:top_n]].tolist()


def main():
    courses = rec.load_courses()
    model = rec.load_model()
    embeddings = rec.get_course_embeddings(model, courses)

    # Safety check: every labelled title must exist in the cleaned dataset.
    known = set(courses["title"])
    for query, relevant in TEST_CASES.items():
        for title in relevant:
            assert title in known, f"Unknown title in test case '{query}': {title}"

    # Three columns:
    #   Semantic     - pure ranking quality (top 5, no minimum score)
    #   App (>=45%)  - what the app shows: weak matches below 45% are hidden,
    #                  and an empty slot counts as "not relevant"
    #   Keyword      - the simple baseline
    print(f"| Query | Semantic P@{K} | App P@{K} (45% min) | Keyword P@{K} |")
    print("|---|---|---|---|")
    semantic_scores, app_scores, keyword_scores = [], [], []
    for query, relevant in TEST_CASES.items():
        ranked = rec.semantic_search(query, courses, embeddings, model, top_n=K, min_score=-1)
        shown = rec.semantic_search(query, courses, embeddings, model, top_n=K)
        s = precision_at_k(ranked["title"].tolist(), relevant)
        a = precision_at_k(shown["title"].tolist(), relevant)
        k = precision_at_k(keyword_search(query, courses), relevant)
        semantic_scores.append(s)
        app_scores.append(a)
        keyword_scores.append(k)
        print(f"| {query} | {s:.2f} | {a:.2f} | {k:.2f} |")

    print(f"| **Average** | **{np.mean(semantic_scores):.2f}** | **{np.mean(app_scores):.2f}** "
          f"| **{np.mean(keyword_scores):.2f}** |")


if __name__ == "__main__":
    main()
