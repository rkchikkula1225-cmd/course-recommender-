import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Online Course Recommender", page_icon="🎓", layout="wide")

@st.cache_data(show_spinner="Loading data...")
def load():
    from pathlib import Path
    base = Path(__file__).parent
    for folder in (base / "data", base):
        for pat in ("course_data*.csv.gz", "course_data*.csv", "course_data*.xlsx", "*.csv.gz", "*.csv", "*.xlsx"):
            hits = sorted(folder.glob(pat))
            if hits:
                f = hits[0]
                return pd.read_excel(f) if f.suffix == ".xlsx" else pd.read_csv(f)
    st.error("Data file not found. Upload course_data.csv.gz (or course_data.xlsx) into the data folder of your GitHub repository.")
    st.stop()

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

tab1, tab2, tab3, tab5, tab4 = st.tabs(["Similar courses", "For a learner", "Browse & filter", "Rating prediction", "About"])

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

@st.cache_resource(show_spinner="Training the rating model...")
def train_rating_model(df):
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, r2_score
    cat = ["course_name", "instructor", "certification_offered", "difficulty_level", "study_material_available"]
    numc = ["course_duration_hours", "enrollment_numbers", "course_price", "feedback_score",
            "time_spent_hours", "previous_courses_taken"]
    enc = {c: LabelEncoder().fit(df[c]) for c in cat}
    X = df[cat + numc].copy()
    for c in cat: X[c] = enc[c].transform(X[c])
    y = df["rating"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    sc = StandardScaler().fit(Xtr)
    m = LinearRegression().fit(sc.transform(Xtr), ytr)
    p = m.predict(sc.transform(Xte))
    return m, sc, enc, cat, numc, float(np.sqrt(mean_squared_error(yte, p))), float(r2_score(yte, p))

with tab5:
    st.subheader("Rating prediction (best model: Linear Regression)")
    st.markdown("Five regression models were compared on the same train/test split. Lower RMSE is better.")
    st.dataframe(pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM"],
        "RMSE": [0.7364, 0.7366, 0.7371, 0.7384, 0.7388],
        "MAE": [0.6045, 0.6044, 0.6048, 0.6054, 0.6059],
        "R2": [-0.0002, -0.0008, -0.0020, -0.0056, -0.0068]}))
    m, sc, enc, cat, numc, rmse, r2 = train_rating_model(df)
    st.caption(f"Live model on this server: RMSE {rmse:.4f}, R2 {r2:.4f}. R2 near 0 means the features barely explain the rating, so the prediction stays close to the average rating.")
    a, b, c = st.columns(3)
    v = {}
    v["course_name"] = a.selectbox("Course", courses, key="p_course")
    v["instructor"] = a.selectbox("Instructor", sorted(df.instructor.unique()))
    v["difficulty_level"] = a.selectbox("Difficulty", ["Beginner", "Intermediate", "Advanced"], key="p_diff")
    v["certification_offered"] = b.selectbox("Certification", ["Yes", "No"])
    v["study_material_available"] = b.selectbox("Study material", ["Yes", "No"])
    v["course_duration_hours"] = b.number_input("Duration (hours)", 1.0, 200.0, float(df.course_duration_hours.median()))
    v["enrollment_numbers"] = c.number_input("Enrollments", 0, 100000, int(df.enrollment_numbers.median()))
    v["course_price"] = c.number_input("Price", 0.0, 1000.0, float(df.course_price.median()))
    v["feedback_score"] = c.number_input("Feedback score", 0.0, 1.0, float(df.feedback_score.median()))
    v["time_spent_hours"] = c.number_input("Time spent (hours)", 0.0, 200.0, float(df.time_spent_hours.median()))
    v["previous_courses_taken"] = c.number_input("Previous courses taken", 0, 30, int(df.previous_courses_taken.median()))
    if st.button("Predict rating"):
        row = pd.DataFrame([v])[cat + numc]
        for k in cat: row[k] = enc[k].transform(row[k])
        pred = float(np.clip(m.predict(sc.transform(row))[0], 1, 5))
        st.metric("Predicted rating (1 to 5)", f"{pred:.2f}")

with tab4:
    st.markdown("""
**How it works**
- **Similar courses**: content-based. Each course gets a profile (price, hours, rating, difficulty mix, certificate) and similar profiles are matched.
- **For a learner**: collaborative. It looks at which courses the same learners rate alike, then predicts a score for courses the learner has not taken.
- **Browse**: filter by difficulty, certificate and price.

Data: `data/course_data.csv.gz`. Courses are matched by name because the same course_id appears under several names in the source.
""")
