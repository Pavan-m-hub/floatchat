# ut.py

PAGE_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>DeepSeaAI • RAG Assistant</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        :root {
            --bg-main: #020617;
            --card-bg: radial-gradient(circle at top left, #0b1220, #020617);
            --accent-1: #0ea5e9;
            --accent-2: #38bdf8;
            --accent-3: #22c55e;
            --accent-danger: #ef4444;
            --accent-warn: #f59e0b;
            --border-soft: rgba(148,163,184,0.25);
            --text-main: #e5e7eb;
            --text-muted: #9ca3af;
            --shadow-deep: 0 24px 60px rgba(15,23,42,0.9);
        }

        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            background:
              radial-gradient(circle at top left, #0f172a 0, #020617 40%, #000 100%);
            color: var(--text-main);
        }

        /* TOP BRAND BAR */
        .topbar {
            position: sticky;
            top: 0;
            z-index: 30;
            height: 56px;
            display: flex;
            align-items: center;
            justify-content: center;
            background:
              radial-gradient(circle at 10% 20%, #0ea5e9, #1d4ed8 40%, #020617 90%);
            color: #f9fafb;
            font-weight: 600;
            letter-spacing: 0.06em;
            box-shadow: 0 10px 30px rgba(15,23,42,0.8);
        }

        /* NAVBAR (SAME ON ALL PAGES) */
        .navbar {
            position: sticky;
            top: 56px;
            z-index: 20;
            height: 44px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(15,23,42,0.96);
            backdrop-filter: blur(18px);
            border-bottom: 1px solid rgba(148,163,184,0.35);
        }
        .nav-inner {
            width: 100%;
            max-width: 1100px;
            padding: 0 16px;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 16px;
        }
        .nav-link {
            font-size: 0.85rem;
            text-decoration: none;
            color: var(--text-muted);
            padding: 6px 11px;
            border-radius: 999px;
            transition: background 0.16s ease, color 0.16s ease, transform 0.12s;
        }
        .nav-link:hover {
            background: rgba(148,163,184,0.16);
            color: var(--text-main);
            transform: translateY(-1px);
        }
        .nav-link.active {
            background: linear-gradient(90deg, #0ea5e9, #22c55e);
            color: #e0f2fe;
            font-weight: 600;
            box-shadow: 0 0 0 1px rgba(15,23,42,0.7),
                        0 10px 25px rgba(8,47,73,0.6);
        }

        /* MAIN LAYOUT */
        .container {
            max-width: 1100px;
            margin: 18px auto 32px;
            padding: 0 16px;
        }

        .grid {
            display: grid;
            grid-template-columns: minmax(0, 2fr) minmax(0, 1.2fr);
            gap: 18px;
        }

        @media (max-width: 900px) {
            .grid {
                grid-template-columns: minmax(0, 1fr);
            }
        }

        .card {
            background: var(--card-bg);
            border-radius: 18px;
            padding: 16px 18px;
            box-shadow: var(--shadow-deep);
            border: 1px solid var(--border-soft);
        }

        .card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
        }

        .card-title {
            font-size: 0.95rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #e5e7eb;
        }

        .card-subtitle {
            font-size: 0.78rem;
            color: var(--text-muted);
        }

        /* CHAT MESSAGES */
        .messages {
            display: flex;
            flex-direction: column-reverse;
            overflow-y: auto;
            max-height: 480px;
            padding: 10px 4px;
            border-radius: 14px;
            background:
              radial-gradient(circle at top, rgba(15,23,42,0.9), rgba(15,23,42,0.92));
            border: 1px solid rgba(15,23,42,0.9);
        }

        .bubble {
            max-width: 78%;
            padding: 10px 12px;
            border-radius: 14px;
            margin: 7px 10px;
            font-size: 0.86rem;
            line-height: 1.4;
            box-shadow: 0 14px 30px rgba(15,23,42,0.9);
            position: relative;
        }

        .bubble.user {
            margin-left: auto;
            background: radial-gradient(circle at 10% -10%, #22c55e, #15803d 50%, #052e16 100%);
            color: #ecfdf5;
        }

        .bubble.bot {
            margin-right: auto;
            background: radial-gradient(circle at 0 0, #0ea5e9, #020617 52%);
            border: 1px solid rgba(56,189,248,0.3);
            color: #e0f2fe;
        }

        .meta {
            font-size: 0.7rem;
            color: rgba(226,232,240,0.7);
            margin-top: 6px;
            text-align: right;
        }

        /* CHAT FORM */
        .chat-form {
            margin-top: 12px;
            display: flex;
            gap: 8px;
            align-items: center;
        }

        .chat-input-wrap {
            position: relative;
            flex: 1;
        }

        .chat-input {
            width: 100%;
            padding: 9px 34px 9px 11px;
            border-radius: 999px;
            border: 1px solid rgba(148,163,184,0.5);
            background: rgba(15,23,42,0.9);
            color: var(--text-main);
            font-size: 0.9rem;
            outline: none;
            box-shadow: 0 0 0 1px rgba(15,23,42,0.7);
        }

        .chat-input::placeholder {
            color: rgba(148,163,184,0.9);
        }

        .chat-input:focus {
            border-color: var(--accent-2);
            box-shadow: 0 0 0 1px rgba(56,189,248,0.7),
                        0 10px 25px rgba(8,47,73,0.7);
        }

        .send-btn,
        .clear-btn,
        .rebuild-btn {
            border-radius: 999px;
            border: none;
            padding: 8px 13px;
            cursor: pointer;
            font-weight: 600;
            font-size: 0.8rem;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            white-space: nowrap;
        }

        .send-btn {
            background: linear-gradient(90deg, #0ea5e9, #22c55e);
            color: #e0f2fe;
        }

        .send-btn:disabled {
            background: linear-gradient(90deg, #1d4ed8, #0369a1);
            opacity: 0.6;
            cursor: not-allowed;
        }

        .clear-btn {
            background: rgba(239,68,68,0.12);
            color: #fecaca;
            border: 1px solid rgba(248,113,113,0.45);
        }

        .rebuild-btn {
            background: rgba(245,158,11,0.14);
            color: #fef3c7;
            border: 1px solid rgba(234,179,8,0.5);
        }

        .send-icon {
            font-size: 0.9rem;
        }

        /* SECONDARY CONTROLS UNDER CHAT */
        .chat-actions-row {
            margin-top: 10px;
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }

        /* SIDEBAR / INFO CARD */
        .info-list {
            margin: 8px 0 0;
            padding: 0;
            list-style: none;
            font-size: 0.8rem;
            color: var(--text-muted);
        }
        .info-list li {
            margin: 4px 0;
        }
        .badge {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 2px 8px;
            font-size: 0.72rem;
            background: rgba(56,189,248,0.18);
            color: #e0f2fe;
            margin-right: 4px;
        }

        .footer-text {
            margin-top: 10px;
            font-size: 0.75rem;
            color: var(--text-muted);
            text-align: center;
        }
    </style>
</head>
<body>
<div class="topbar">
    🌊 DeepSeaAI • RAG CONSOLE
</div>

<div class="navbar">
    <div class="nav-inner">
        <a href="/" class="nav-link">Home</a>
        <a href="/chat" class="nav-link active">Chat</a>
        <a href="/about" class="nav-link">Explorer</a>
    </div>
</div>

<div class="container">
    <div class="grid">
        <!-- CHAT COLUMN -->
        <div class="card">
            <div class="card-header">
                <div>
                    <div class="card-title">Chat console</div>
                    <div class="card-subtitle">
                        Conversational RAG over your Argo profiles, backed by Gemini.
                    </div>
                </div>
            </div>

            <div class="messages">
                {{ messages_html|safe }}
            </div>

            {% if tts_url %}
            <div style="margin-top:10px;">
                <audio controls style="width:100%;">
                    <source src="{{ tts_url }}" type="audio/mpeg">
                    Your browser does not support the audio element.
                </audio>
            </div>
            {% endif %}

            <form method="POST" class="chat-form">
                <div class="chat-input-wrap">
                    <input
                        type="text"
                        name="message"
                        class="chat-input"
                        placeholder="{{ 'Thinking...' if loading else 'Ask about salinity, temperature, locations…' }}"
                        {% if loading %}disabled{% endif %}
                        autocomplete="off"
                    />
                </div>
                <button type="submit" class="send-btn" {% if loading %}disabled{% endif %}>
                    <span class="send-icon">➤</span>
                    <span>{{ 'Sending' if loading else 'Send' }}</span>
                </button>
            </form>

            <div class="chat-actions-row">
                <form method="POST">
                    <input type="hidden" name="clear" value="1">
                    <button type="submit" class="clear-btn">Clear</button>
                </form>

                <form method="POST">
                    <input type="hidden" name="rebuild" value="1">
                    <button type="submit" class="rebuild-btn">Rebuild FAISS</button>
                </form>
            </div>

            <div class="footer-text">
                DeepSeaAI uses FAISS + SBERT for retrieval and Gemini for generation. Your key runs locally.
            </div>
        </div>

        <!-- SIDEBAR COLUMN -->
        <div class="card">
            <div class="card-header">
                <div>
                    <div class="card-title">Session & tips</div>
                    <div class="card-subtitle">
                        Quick notes about how this assistant works.
                    </div>
                </div>
            </div>
            <ul class="info-list">
                <li><span class="badge">1</span>Upload Argo <code>.nc</code> files into the <code>nc_uploads</code> folder.</li>
                <li><span class="badge">2</span>Rebuild the FAISS index once using the <strong>Rebuild FAISS</strong> button.</li>
                <li><span class="badge">3</span>Ask location-based questions like "mean salinity near 10°N, 150°W".</li>
                <li><span class="badge">4</span>Use <code>debug: meta.texts</code> or <code>debug: nc files</code> to inspect the index.</li>
                <li><span class="badge">5</span>Audio replies are generated using gTTS if available.</li>
            </ul>
        </div>
    </div>
</div>
</body>
</html>
"""
