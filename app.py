"""
app.py — Day 6. Minimal Streamlit front end so you can demo this live in an
interview instead of reading code off a screen.

Run with: streamlit run app.py
"""

import os
import streamlit as st
from orchestrator import run

st.set_page_config(page_title="ResearchScout", page_icon="🔎")
st.title("🔎 ResearchScout")
st.caption("Multi-agent research briefing generator with a grounding-checked critique loop")

if not os.environ.get("ANTHROPIC_API_KEY"):
    st.error("Set ANTHROPIC_API_KEY in your environment before running this app.")
    st.stop()

topic = st.text_input("Research topic", placeholder="e.g. efficient LLM inference")
per_query = st.slider("Results per query per source", min_value=1, max_value=5, value=3)

if st.button("Generate briefing", type="primary") and topic:
    log_container = st.expander("Agent trace (live log)", expanded=True)
    progress_text = st.empty()

    with st.spinner("Running agent pipeline..."):
        # Streamlit doesn't easily capture print() output live without extra
        # plumbing, so we just show a spinner during the run and render the
        # full trace afterward from the returned log.
        result = run(topic, per_query=per_query, verbose=True)

    if result.get("error"):
        st.error(f"Failed: {result['error']}")
    else:
        st.success("Briefing generated")

        st.subheader("Final briefing")
        st.markdown(result["final_briefing"])

        st.subheader("Sources used")
        for s in result["sources"]:
            st.markdown(f"- [{s['title']}]({s['url']}) ({s['kind']})")

        with log_container:
            st.write(f"**Adaptive retries:** {len(result.get('adaptive_retries', []))}")
            for r in result.get("adaptive_retries", []):
                st.write(f"- '{r['original']}' → '{r['broadened']}' (yielded {r['original_yield']} initially)")

            st.write(f"**Critique rounds:** {len(result['iterations'])}")
            for it in result["iterations"]:
                st.write(
                    f"Round {it['round']}: critic={it['critic_verdict']}, "
                    f"grounding_rate={it['grounding_rate']}, "
                    f"critic/embedding agree={it['critic_embedding_agree']}"
                )
                if it["critic_issues"]:
                    st.write(f"  Issues: {it['critic_issues']}")
