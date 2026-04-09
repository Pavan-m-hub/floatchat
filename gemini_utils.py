# gemini_utils.py
import google.generativeai as genai
from config import GEMINI_API_KEY, DATA_ROOT

MODEL_HANDLE = None

if GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        MODEL_HANDLE = genai.GenerativeModel("gemini-2.5-flash")
        print("[INFO] Gemini model gemini-2.5-flash initialized.")
    except Exception as e:
        print(f"[WARN] Could not initialize Gemini model: {e}")
        MODEL_HANDLE = None
else:
    print("[INFO] Gemini API key not set; app will work in retrieval-only mode.")


def _extract_text(resp):
    """
    Safe text extractor for Gemini GenerateContentResponse.
    """
    try:
        candidates = getattr(resp, "candidates", None)
        if candidates:
            cand = candidates[0]
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) if content else None

            if parts:
                collected = []
                for part in parts:
                    text_val = getattr(part, "text", None)
                    if text_val:
                        collected.append(text_val)
                if collected:
                    return "".join(collected)

            finish_reason = getattr(cand, "finish_reason", None)
            return f"(No response text returned by model. finish_reason={finish_reason})"

        return "(No candidates returned by model.)"
    except Exception as e:
        return f"(Response parse error inside extractor: {e})"


def generate_with_gemini(question, retrieved_texts, faiss_meta):
    """
    Call Gemini with user question + retrieved context.

    - debug: meta.texts  -> dumps all indexed documents
    - debug: nc files    -> lists all .nc files

    For normal questions:
    - Use the Argo/NetCDF profile summaries when they are relevant.
    - ALSO allow Gemini to use its general scientific knowledge.
    """
    global MODEL_HANDLE, DATA_ROOT

    q_lower = (question or "").lower().strip()

    # ---------- DEBUG HANDLERS (no Gemini) ----------
    if q_lower.startswith("debug:"):
        if "meta.texts" in q_lower:
            texts = faiss_meta.get("texts", []) if faiss_meta else []
            if not texts:
                return "Debug: no documents indexed (faiss_meta.texts is empty)."
            joined = "\n".join(texts)
            return f"Debug: currently indexed {len(texts)} documents:\n\n{joined}"

        if "nc files" in q_lower:
            try:
                files = list(DATA_ROOT.rglob("*.nc"))
                if not files:
                    return (
                        f"Debug: no .nc files found under DATA_ROOT = {DATA_ROOT.resolve()}.\n"
                        f"Make sure your .nc files are inside the 'nc_uploads' folder next to this script."
                    )
                lines = [f"{i+1}. {f}" for i, f in enumerate(files)]
                return (
                    f"Debug: found {len(files)} .nc files under {DATA_ROOT.resolve()}:\n\n"
                    + "\n".join(lines)
                )
            except Exception as e:
                return f"Debug: error while listing .nc files: {e}"

        return "Debug: unrecognized debug command. Try 'debug: meta.texts' or 'debug: nc files'."

    # ---------- NORMAL PATH ----------
    if MODEL_HANDLE is None:
        return (
            "Gemini is not configured, so I can’t generate answers from your data right now. "
            "Please set GEMINI_API_KEY in the environment and restart the app."
        )

    # Build a compact summary of ALL profiles from faiss_meta
    profile_lines = []
    if faiss_meta:
        ids = faiss_meta.get("ids", [])
        metas = faiss_meta.get("metas", [])
        for i, (pid, m) in enumerate(zip(ids, metas), start=1):
            if not m:
                continue
            lat = m.get("lat", "NA")
            lon = m.get("lon", "NA")
            t = m.get("time", "NA")
            mt = m.get("mean_temp", "NA")
            mp = m.get("mean_psal", "NA")
            profile_lines.append(
                f"[PROFILE {i}] id={pid}, lat={lat}, lon={lon}, time={t}, "
                f"mean_temp={mt}, mean_psal={mp}"
            )

    profiles_block = "\n".join(profile_lines) if profile_lines else "(no profiles indexed yet)"

    retrieved_block = "\n".join(
        f"[RETRIEVED {i+1}] {t}" for i, t in enumerate(retrieved_texts)
    ) if retrieved_texts else "(no retrieved documents for this query)"

    prompt = (
        "You are FloatChat, a helpful assistant for oceanographic and general questions.\n"
        "You are given:\n"
        "1) A list of all indexed profiles with ID, location, and mean temperature/salinity.\n"
        "2) A few top retrieved profile summaries related to the user's question.\n\n"
        "=== ALL PROFILES SUMMARY ===\n"
        f"{profiles_block}\n\n"
        "=== TOP RETRIEVED DOCUMENTS ===\n"
        f"{retrieved_block}\n\n"
        "Use this data when it is relevant to the user’s question (for example, to compute statistics\n"
        "or to give values for specific profiles). If the question is general, you may also use your own\n"
        "scientific and common-sense knowledge. If both are relevant, combine them.\n"
        "- Answer in the SAME LANGUAGE as the user's question.\n\n"
        f"User question: {question}\n"
    )

    try:
        resp = MODEL_HANDLE.generate_content(
            prompt,
            generation_config={"max_output_tokens": 500, "temperature": 0.4},
        )
        text = _extract_text(resp)

        if not text or text.startswith("(No response text returned"):
            return (
                "I tried to use Gemini to answer, but it returned no text. "
                "You can try rephrasing the question."
            )

        return text
    except Exception as e:
        return f"Gemini call failed: {e}"
