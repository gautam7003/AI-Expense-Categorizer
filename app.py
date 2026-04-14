import streamlit as st
import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="AI Expense Analyzer", layout="wide")

st.title("💸 AI Expense Analyzer")
st.write("Smart ML + AI Insights Dashboard 🚀")

# ---------- LOAD MODEL ----------
try:
    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
except:
    st.error("⚠️ Train model first!")
    st.stop()

# ---------- MODE ----------
mode = st.sidebar.radio("Select Mode", ["Manual Input", "Upload CSV"])

# ---------- MANUAL INPUT ----------
if mode == "Manual Input":
    st.subheader("✍️ Enter Expense")

    text = st.text_input("Enter expense")

    if st.button("Predict"):
        if text:
            vec = vectorizer.transform([text])
            pred = model.predict(vec)[0]

            prob = model.predict_proba(vec)
            conf = np.max(prob) * 100

            st.success(f"Category: {pred}")
            st.info(f"Confidence: {conf:.2f}%")
        else:
            st.warning("Enter something")

# ---------- CSV UPLOAD ----------
else:
    st.subheader("📂 Upload CSV File")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file is not None:
        df = pd.read_csv(file)

        st.write("### 📄 Data Preview")
        st.dataframe(df)

        # detect text column
        text_col = df.select_dtypes(include=['object']).columns[0]

        if st.button("Analyze Expenses 🚀"):

            vec = vectorizer.transform(df[text_col].astype(str))
            preds = model.predict(vec)
            probs = model.predict_proba(vec)

            df["Category"] = preds
            df["Confidence (%)"] = np.max(probs, axis=1) * 100

            st.write("### ✅ Results")
            st.dataframe(df)

            # COUNTS
            counts = df["Category"].value_counts()
            total = counts.sum()

            # DEFINE HERE (IMPORTANT FIX)
            top_cat = counts.idxmax()

            # PIE CHART
            st.subheader("📊 Distribution")
            fig, ax = plt.subplots()
            ax.pie(counts, labels=counts.index, autopct='%1.1f%%')
            st.pyplot(fig)

            # BAR CHART
            st.subheader("📈 Category Count")
            st.bar_chart(counts)

            # -------- INSIGHTS --------
            st.subheader("🧠 Smart Insights")

            top_pct = (counts.max() / total) * 100
            st.success(f"Most spending: {top_cat} ({top_pct:.1f}%)")

            if top_pct > 50:
                st.warning("⚠️ High spending in one category!")
            elif top_pct > 30:
                st.info("💡 Try balancing your expenses.")
            else:
                st.success("✅ Good spending balance!")

            # -------- MONTHLY REPORT --------
            st.subheader("📅 Monthly Report")

            report = []
            for cat in counts.index:
                pct = (counts[cat] / total) * 100
                report.append([cat, f"{pct:.1f}%"])

            report_df = pd.DataFrame(report, columns=["Category", "Percentage"])
            st.table(report_df)

            # -------- AI TIPS --------
            st.subheader("💡 AI Spending Tips")

            tips = {
                "Food": "Cook more at home 🍳",
                "Travel": "Use public transport 🚍",
                "Bills": "Reduce electricity usage 💡",
                "Shopping": "Avoid impulse buying 🛒",
                "Entertainment": "Limit subscriptions 🎬"
            }

            for cat in counts.index:
                if cat in tips:
                    st.write(f"{cat}: {tips[cat]}")

            # -------- CHATBOT --------
            st.subheader("🤖 Ask AI About Your Expenses")

            user_q = st.text_input("Ask something (e.g., Where am I spending most?)")

            if user_q:
                q = user_q.lower()

                if "most" in q:
                    st.write(f"You spend most on {top_cat}")
                elif "reduce" in q:
                    st.write("Try reducing spending in high categories.")
                elif "tips" in q:
                    st.write("Focus on saving in Food, Travel, and Shopping.")
                else:
                    st.write("I can help analyze your expenses!")

            # DOWNLOAD
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Result", csv, "result.csv")