"""StudyPilot - Day 1: study plan generator (Streamlit)."""
import json
import os
import re
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

# Model name. If you get a "model not found" error, open Google AI Studio,
# pick a model in the Playground, copy its model ID and paste it here.
MODEL = "gemini-3.5-flash"


def get_api_key():
    """Read the key from Streamlit secrets (deployed) or an environment variable (laptop)."""
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.environ.get("GEMINI_API_KEY")


def call_llm(system_prompt, user_prompt, max_tokens=3000):
    """The ONLY function that talks to the AI. To switch provider later, change just this."""
    key = get_api_key()
    if not key:
        raise RuntimeError("API key not found. Set GEMINI_API_KEY (see README).")
    client = genai.Client(api_key=key)
    reply = client.models.generate_content(
        model=MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=max_tokens,
        ),
    )
    return reply.text


def extract_json(text):
    """Pull a JSON list out of the AI reply, even if it adds extra words or ``` fences."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("No JSON list found in the AI reply.")
    return json.loads(text[start : end + 1])


def generate_plan(topics, exam_date, hours_per_day):
    today = date.today()
    days_left = (exam_date - today).days
    system = (
        "You are StudyPilot, a study planning agent. "
        "Reply with ONLY a JSON list. No explanation."
    )
    user = f"""Create a day-wise study plan.
Today: {today.isoformat()}
Exam date: {exam_date.isoformat()}
Days available: {days_left}
Hours per day: {hours_per_day}
Topics (one per line):
{topics}

Rules:
- Put harder or bigger topics earlier and leave the last 2 days for revision.
- Do not give more than {hours_per_day} hours in a day.
- Each item must look like:
  {{"day": 1, "date": "YYYY-MM-DD", "topics": ["Topic A"], "hours": 2, "goal": "short goal"}}
"""
    return extract_json(call_llm(system, user))


# ---------------- Screen ----------------
st.set_page_config(page_title="StudyPilot", page_icon="📚")
st.title("📚 StudyPilot")
st.caption("Your AI study buddy that plans, tests and adapts.")

topics = st.text_area("Topics / syllabus (one per line)", height=160,
                      placeholder="Arrays\nLinked Lists\nStacks and Queues\nTrees\nGraphs")
exam_date = st.date_input("Exam date", min_value=date.today() + timedelta(days=1),
                          value=date.today() + timedelta(days=14))
hours = st.number_input("Hours you can study per day", min_value=0.5, max_value=12.0, value=2.0, step=0.5)

if st.button("Generate my plan", type="primary"):
    if not topics.strip():
        st.warning("Please enter at least one topic.")
    elif (exam_date - date.today()).days > 60:
        st.warning("Please pick an exam date within 60 days for this demo.")
    else:
        with st.spinner("StudyPilot is planning..."):
            try:
                st.session_state["plan"] = generate_plan(topics, exam_date, hours)
            except Exception as e:
                st.error(f"Something went wrong: {e}")

if "plan" in st.session_state:
    st.subheader("Your study plan")
    rows = [{"Day": p.get("day"), "Date": p.get("date"),
             "Topics": ", ".join(p.get("topics", [])),
             "Hours": p.get("hours"), "Goal": p.get("goal", "")}
            for p in st.session_state["plan"]]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
