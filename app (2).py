"""StudyPilot - an agentic AI study buddy (Streamlit).

Agent loop:  PLAN -> ACT (notes + quiz) -> OBSERVE (scores, missed days) -> RE-PLAN
"""
import json
import os
import re
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

# If you get a "model not found" error, open Google AI Studio, pick a model
# in the Playground, copy its model ID and paste it here.
MODEL = "gemini-3.5-flash"
WEAK_SCORE = 60  # below this percent, a topic is treated as "weak"


# ======================= AI helper (only place that calls the AI) =======================
def get_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.environ.get("GEMINI_API_KEY")


def call_llm(system_prompt, user_prompt, max_tokens=6000):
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
    """Pull a JSON list or object out of the AI reply (even with ``` fences or extra words)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    positions = [p for p in (text.find("["), text.find("{")) if p != -1]
    if not positions:
        raise ValueError("No JSON found in the AI reply.")
    start = min(positions)
    closer = "]" if text[start] == "[" else "}"
    end = text.rfind(closer)
    if end == -1:
        raise ValueError("The AI reply was cut off. Please try again.")
    return json.loads(text[start : end + 1])


# ======================= Agent tools =======================
def generate_plan(topics, exam_date, hours_per_day):
    today = date.today()
    system = "You are StudyPilot, a study planning agent. Reply with ONLY a JSON list. No explanation."
    user = f"""Create a day-wise study plan.
Today: {today.isoformat()}
Exam date: {exam_date.isoformat()}
Days available: {(exam_date - today).days}
Hours per day: {hours_per_day}
Topics (one per line):
{topics}

Rules:
- Put harder or bigger topics earlier and leave the last 2 days for revision.
- Do not give more than {hours_per_day} hours in a day.
- Each item must look like:
  {{"day": 1, "date": "YYYY-MM-DD", "topics": ["Topic A"], "hours": 2, "goal": "short goal"}}
"""
    plan = extract_json(call_llm(system, user))
    for p in plan:
        p["status"] = "pending"
    return plan


def generate_session(day_item):
    system = "You are StudyPilot, a teaching agent. Reply with ONLY a JSON object. No explanation."
    user = f"""Prepare today's study session for a student.
Topics: {", ".join(day_item["topics"])}
Goal: {day_item.get("goal", "")}

Return JSON exactly like this:
{{"notes": "short notes in markdown, max 200 words, simple English",
  "questions": [
    {{"q": "question text", "options": ["A", "B", "C", "D"], "answer": 0, "explanation": "one line"}}
  ]}}
Make exactly 5 multiple-choice questions. "answer" is the index (0-3) of the correct option.
"""
    data = extract_json(call_llm(system, user))
    data["questions"] = data["questions"][:5]
    return data


def replan(plan, exam_date, hours_per_day):
    """The agent reads progress (scores, missed days) and rebuilds the remaining schedule."""
    today = date.today()
    done = [p for p in plan if p.get("status") == "done"]
    remaining = [p for p in plan if p.get("status") != "done"]
    remaining_topics = []
    for p in remaining:
        for t in p["topics"]:
            if t not in remaining_topics:
                remaining_topics.append(t)
    weak = weak_topics(plan)
    missed_days = [p["day"] for p in plan if p.get("status") == "missed"]
    next_day = max([p["day"] for p in done], default=0) + 1
    days_left = (exam_date - today).days

    system = "You are StudyPilot, a re-planning agent. Reply with ONLY a JSON list. No explanation."
    user = f"""Rebuild the REMAINING study schedule.
Today: {today.isoformat()}
Exam date: {exam_date.isoformat()}
Days available: {days_left}
Hours per day: {hours_per_day}
Topics still to cover: {remaining_topics}
Weak topics (scored below {WEAK_SCORE}%), give these extra time and repeat them: {weak}
Missed days: {missed_days}
Start numbering from day {next_day}.

Rules:
- Start from today. Do not go past the exam date.
- Cover every topic still to cover, and repeat weak topics once more.
- Keep the last 1-2 days for revision.
- Never exceed {hours_per_day} hours per day.
- Each item: {{"day": {next_day}, "date": "YYYY-MM-DD", "topics": ["Topic"], "hours": 2, "goal": "short goal"}}
"""
    new_items = extract_json(call_llm(system, user))
    for p in new_items:
        p["status"] = "pending"
    summary = (f"Missed days: {missed_days or 'none'}. "
               f"Weak topics: {weak or 'none'}. "
               f"Rebuilt {len(new_items)} remaining day(s).")
    return done + new_items, summary


def weak_topics(plan):
    weak = []
    for p in plan:
        if p.get("status") == "done" and p.get("score", 100) < WEAK_SCORE:
            for t in p["topics"]:
                if t not in weak:
                    weak.append(t)
    return weak


# ======================= Small helpers =======================
def log(msg):
    st.session_state.log.append(f"{date.today().isoformat()}: {msg}")


def plan_table(plan):
    rows = [{"Day": p.get("day"), "Date": p.get("date"),
             "Topics": ", ".join(p.get("topics", [])),
             "Hours": p.get("hours"), "Status": p.get("status", "pending"),
             "Score": f"{p['score']}%" if "score" in p else ""} for p in plan]
    return pd.DataFrame(rows)


def show_df(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:  # older Streamlit versions
        st.dataframe(df, use_container_width=True, hide_index=True)


def day_label(p):
    return f"Day {p['day']} ({p.get('date')}): {', '.join(p['topics'])}"


# ======================= Screen =======================
st.set_page_config(page_title="StudyPilot", page_icon="📚")
for key, default in [("plan", None), ("sessions", {}), ("results", {}), ("nonce", 0),
                     ("log", []), ("exam_date", None), ("hours", 2.0), ("replan_note", ""), ("flash", "")]:
    if key not in st.session_state:
        st.session_state[key] = default

st.title("📚 StudyPilot")
st.caption("Your AI study buddy that plans, teaches, tests and re-plans on its own.")
tab1, tab2, tab3 = st.tabs(["1. Plan", "2. Study and Quiz", "3. Progress and Re-plan"])

# ---------- Tab 1: Plan ----------
with tab1:
    topics = st.text_area("Topics / syllabus (one per line)", height=150,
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
                    st.session_state.plan = generate_plan(topics, exam_date, hours)
                    st.session_state.exam_date, st.session_state.hours = exam_date, hours
                    st.session_state.sessions, st.session_state.results = {}, {}
                    log(f"Created a {len(st.session_state.plan)}-day plan.")
                except Exception as e:
                    st.error(f"Something went wrong: {e}")
    if st.session_state.plan:
        st.subheader("Your study plan")
        show_df(plan_table(st.session_state.plan))
        st.info("Next: open the **Study and Quiz** tab.")

# ---------- Tab 2: Study and Quiz ----------
with tab2:
    plan = st.session_state.plan
    if not plan:
        st.info("Create a plan first in tab 1.")
    else:
        choices = [p for p in plan if p.get("status") != "done"] or plan
        label = st.selectbox("Pick a day", [day_label(p) for p in choices])
        item = choices[[day_label(p) for p in choices].index(label)]
        day = item["day"]
        if st.button("Prepare this day's notes and quiz"):
            with st.spinner("StudyPilot is preparing your session..."):
                try:
                    st.session_state.sessions[day] = generate_session(item)
                    st.session_state.results.pop(day, None)
                    st.session_state.nonce += 1
                    log(f"Prepared notes and a 5-question quiz for day {day}.")
                except Exception as e:
                    st.error(f"Something went wrong: {e}")
        session = st.session_state.sessions.get(day)
        if session:
            st.markdown("### Notes")
            st.markdown(session["notes"])
            st.markdown("### Quiz")
            n = st.session_state.nonce
            with st.form(f"quiz_{day}_{n}"):
                answers = [st.radio(f"{i+1}. {q['q']}", q["options"], index=None, key=f"q_{day}_{i}_{n}")
                           for i, q in enumerate(session["questions"])]
                submitted = st.form_submit_button("Submit answers")
            if submitted:
                correct, details = 0, []
                for q, a in zip(session["questions"], answers):
                    ok = a is not None and q["options"].index(a) == q["answer"]
                    correct += ok
                    details.append((q, ok))
                pct = round(100 * correct / len(session["questions"]))
                st.session_state.results[day] = {"pct": pct, "details": details}
                for p in plan:
                    if p["day"] == day:
                        p["status"], p["score"] = "done", pct
                log(f"Day {day} quiz scored {pct}%.")
            result = st.session_state.results.get(day)
            if result:
                st.success(f"Your score: {result['pct']}%")
                for q, ok in result["details"]:
                    st.write(("✅ " if ok else "❌ ") + q["q"])
                    st.caption(f"Answer: {q['options'][q['answer']]}. {q.get('explanation', '')}")
                if weak_topics(plan):
                    st.warning("Weak topics so far: " + ", ".join(weak_topics(plan)) +
                               ". Use the Re-plan button in tab 3.")

# ---------- Tab 3: Progress and Re-plan ----------
with tab3:
    plan = st.session_state.plan
    if not plan:
        st.info("Create a plan first in tab 1.")
    else:
        st.subheader("Your progress")
        show_df(plan_table(plan))
        scored = {f"Day {p['day']}": p["score"] for p in plan if "score" in p}
        if scored:
            st.bar_chart(pd.Series(scored))

        st.subheader("Missed a day?")
        if st.session_state.flash:
            st.success(st.session_state.flash)
            st.session_state.flash = ""
        pending = [p for p in plan if p.get("status") == "pending"]
        if pending:
            miss_label = st.selectbox("Mark a day as missed", [day_label(p) for p in pending])
            if st.button("Mark as missed"):
                miss = pending[[day_label(p) for p in pending].index(miss_label)]
                miss["status"] = "missed"
                st.session_state.flash = f"Day {miss['day']} marked as missed."
                log(f"Day {miss['day']} marked as missed.")
                st.rerun()
        else:
            st.caption("No pending days.")
        missed = [p for p in plan if p.get("status") == "missed"]
        if missed:
            st.caption("Currently marked as missed: " + ", ".join(f"Day {p['day']}" for p in missed))
            undo_label = st.selectbox("Marked by mistake? Pick a day to restore", [day_label(p) for p in missed])
            if st.button("Undo (restore this day)"):
                back = missed[[day_label(p) for p in missed].index(undo_label)]
                back["status"] = "pending"
                st.session_state.flash = f"Day {back['day']} restored to pending."
                log(f"Day {back['day']} restored to pending.")
                st.rerun()

        st.subheader("Let StudyPilot re-plan")
        st.caption("The agent reads your scores and missed days, then rebuilds the rest of your schedule.")
        if st.button("Re-plan now", type="primary"):
            if (st.session_state.exam_date - date.today()).days < 1:
                st.warning("The exam date is too close to re-plan.")
            else:
                with st.spinner("StudyPilot is re-planning..."):
                    try:
                        new_plan, summary = replan(plan, st.session_state.exam_date, st.session_state.hours)
                        st.session_state.plan = new_plan
                        st.session_state.replan_note = summary
                        log("Re-planned. " + summary)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Something went wrong: {e}")
        if st.session_state.replan_note:
            st.success("Plan updated. " + st.session_state.replan_note)

        with st.expander("Agent activity log"):
            for line in st.session_state.log:
                st.write("• " + line)
