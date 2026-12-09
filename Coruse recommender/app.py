import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Online Course Recommender", page_icon="🎓", layout="wide")

@st.cache_data(show_spinner="Loading data...")
def load():
    return pd.read_csv("data/course_data.csv.gz")

@st.cache_data(show_spinner="Building recommenders...")
def build(df):
    # one profile per course name (course_id repeats across names, so name is the reliable item)
    num = ["course_duration_hours", "rating", "enrollment_numbers", "course_price",
           "feedback_score", "time_spent_hours"]
    g = df.groupby("course_name")
    prof = g[num].mean()
    prof["certified"] = g["certification_offered"].apply(lambda s: (s == "Yes").mean())
    prof["material"] = g["study_material_available"].apply(lambda s: (s == "Yes").mean())
    diff = pd.crosstab(df["course_name"], df["difficulty_level"], normalize="index")
    prof = prof.join(diff)
    X = StandardScaler().fit_transform(prof)
    content_sim = pd.DataFrame(cosine_similarity(X), index=prof.index, columns=prof.index)
    # item-based collaborative filtering on user ratings (mean-centred)
    m = df.groupby(["user_id", "course_name"])["rating"].mean().unstack()
    centred = m.sub(m.mean(axis=1), axis=0).fillna(0)
    cf_sim = pd.DataFrame(cosine_similarity(centred.T), index=m.columns, columns=m.columns)
    return prof, content_sim, cf_sim, m

df = load()
prof, content_sim, cf_sim, ratings = build(df)
courses = sorted(prof.index)

st.title("🎓 Online Course Recommendation System")
st.caption(f"{len(df):,} enrolments · {df.user_id.nunique():,} learners · {len(courses)} courses")

tab1, tab2, tab3, tab4 = st.tabs(["Similar courses", "For a learner", "Browse & filter", "About"])

with tab1:
    c = st.selectbox("Pick a course you liked", courses)
    n = st.slider("How many recommendations", 1, 10, 5, key="n1")
    out = content_sim[c].drop(c).sort_values(ascending=False).head(n)
    res = prof.loc[out.index, ["rating", "course_price", "course_duration_hours"]].round(2)
    res.insert(0, "Similarity", out.round(3))
    res.columns = ["Similarity", "Avg rating", "Avg price", "Avg hours"]
    st.dataframe(res)

with tab2:
    uid = st.number_input("Learner ID (user_id)", min_value=int(df.user_id.min()), max_value=int(df.user_id.max()),
                          value=int(df.user_id.iloc[0]), step=1)
    n2 = st.slider("How many recommendations", 1, 10, 5, key="n2")
    if uid not in ratings.index:
        st.error("This learner ID is not in the data. Try another one.")
    else:
        mine = ratings.loc[uid].dropna()
        st.write("**Already taken:**")
        st.dataframe(mine.rename("Your rating").to_frame())
        w = mine - ratings.loc[uid].mean()
        scores = {}
        for c in courses:
            if c in mine.index: continue
            s = cf_sim.loc[c, mine.index]
            den = s.abs().sum()
            base = prof.loc[c, "rating"]
            scores[c] = base + (float((s * w).sum() / den) if den else 0.0)
        top = pd.Series(scores).sort_values(ascending=False).head(n2)
        st.write("**Recommended for this learner:**")
        st.dataframe(top.round(2).rename("Predicted score").to_frame())

with tab3:
    c1, c2, c3 = st.columns(3)
    lvl = c1.multiselect("Difficulty", ["Beginner", "Intermediate", "Advanced"], default=["Beginner", "Intermediate", "Advanced"])
    cert = c2.selectbox("Certificate", ["Any", "Yes", "No"])
    maxp = c3.slider("Max price", float(df.course_price.min()), float(df.course_price.max()), float(df.course_price.max()))
    f = df[df.difficulty_level.isin(lvl) & (df.course_price <= maxp)]
    if cert != "Any": f = f[f.certification_offered == cert]
    if f.empty:
        st.warning("No courses match these filters.")
    else:
        t = f.groupby("course_name").agg(Learners=("user_id", "nunique"), AvgRating=("rating", "mean"),
                                         AvgPrice=("course_price", "mean"), AvgHours=("course_duration_hours", "mean")).round(2)
        st.dataframe(t.sort_values("AvgRating", ascending=False))
        st.bar_chart(t["AvgRating"])

with tab4:
    st.markdown("""
**How it works**
- **Similar courses**: content-based. Each course gets a profile (price, hours, rating, difficulty mix, certificate) and similar profiles are matched.
- **For a learner**: collaborative. It looks at which courses the same learners rate alike, then predicts a score for courses the learner has not taken.
- **Browse**: filter by difficulty, certificate and price.

Data: `data/course_data.csv.gz`. Courses are matched by name because the same course_id appears under several names in the source.
""")
