Refactor the Streamlit frontend of my multi-agent document chatbot to fix major UX and design issues and make it production-level.

The current UI has problems with:
- weak visual hierarchy
- unclear user flow
- poor empty states
- inconsistent buttons
- underutilized chart panel
- cluttered sidebar
- unstructured suggested prompts

Your task:
Redesign the frontend to follow a clear, guided, professional UX.

==================================================
1. DEFINE A CLEAR USER FLOW (CRITICAL)
==================================================

The UI must guide the user through this flow:

Step 1 → Upload document  
Step 2 → Choose action (prompt or suggestion)  
Step 3 → View results (chat + charts)

Implementation:

- Add a hero section at the top of the main area:
  Title: “Analyze your documents with AI”
  Subtitle: “Upload a PDF or CSV and get insights, charts, and answers instantly”

- Add PRIMARY CTA button:
  → “Upload File”

- Place file uploader directly below this CTA.

- After upload:
  - show success state
  - unlock suggested prompts
  - update chart panel

==================================================
2. FIX VISUAL HIERARCHY
==================================================

Make importance clear:

Priority order:
1. Hero section (largest, strongest)
2. Primary CTA (Upload File)
3. Chat input
4. Suggested prompts
5. Secondary info

Implementation:
- Increase hero title font (32–40px)
- Use spacing to separate sections
- Reduce visual weight of less important text

==================================================
3. REDESIGN RIGHT PANEL (CHART AREA)
==================================================

Transform it from “dead space” into a guided assistant panel.

Default state:
- show a centered card with:
  - icon (chart/analytics)
  - title: “No chart generated yet”
  - description:
    “Ask for a chart or upload structured data to visualize insights.”

- Add buttons:
  - “Generate Chart”
  - “Upload CSV”
  - “Create Sample Chart”

When chart exists:
- display Plotly chart
- show title
- show short insight
- show source file

Make panel visually strong:
- rounded card
- light background or subtle gradient
- shadow
- padding

==================================================
4. STANDARDIZE BUTTON SYSTEM
==================================================

Create 3 button types:

Primary:
- filled (blue)
- used for: Upload, Generate Chart

Secondary:
- outlined
- used for: actions like “New Chat”

Tertiary:
- ghost/minimal
- used for small actions

Apply consistently across the UI.

==================================================
5. CLEAN SIDEBAR UX
==================================================

Fix sidebar issues:

- Keep ONLY ONE “New Chat” button (top)
- Add section headers:
  - Conversations
  - Uploaded Files

- Improve active chat:
  - background highlight
  - left border accent

- Add spacing between items
- Truncate long chat names

==================================================
6. STRUCTURE SUGGESTED PROMPTS
==================================================

Replace flat list with grouped layout:

Sections:

📊 Analysis
- “Summarize document”
- “Key insights”

📈 Visualization
- “Generate revenue chart”
- “Plot trends”

⚠️ Risks
- “What risks exist?”
- “What anomalies are present?”

Each group:
- has title
- uses smaller rounded buttons
- visually separated

Optional:
- convert to grid layout (2–3 columns)

==================================================
7. IMPROVE CHAT INPUT
==================================================

Make it feel like the main interaction:

- increase height
- rounded container
- add placeholder:
  “Ask a question or analyze your documents…”

- optional:
  add icons:
  - 📎 upload
  - 📊 chart
  - ✨ suggestions

==================================================
8. IMPROVE EMPTY STATES
==================================================

Replace plain text with rich empty states:

Each empty state must include:
- icon
- title
- short description
- action button
- example prompts

Example:
Title: “Start analyzing your documents”
Description:
“Upload a file or try one of the suggested actions below.”
Example:
→ “Generate a revenue chart”
→ “Summarize the document”

==================================================
9. ADD DEPTH (VISUAL LAYERS)
==================================================

Fix flat design:

- wrap sections in cards
- use:
  - border-radius: 16–24px
  - subtle shadow
  - padding

- separate:
  - hero section
  - chat area
  - chart panel

==================================================
10. COLOR & CONTRAST FIX
==================================================

Improve readability:

- text primary: #1F2937
- text secondary: #4B5563
- borders: #E5E7EB

- ensure contrast is strong enough (WCAG AA)

==================================================
11. LAYOUT STRUCTURE (FINAL)
==================================================

Sidebar (left):
- logo/title
- New Chat
- Conversations
- Uploaded Files

Main area (center):
- Hero section
- Upload CTA
- Suggested prompts (grouped)
- Chat messages
- Chat input

Right panel:
- Chart / Insights panel
- Empty state or chart display

==================================================
12. IMPLEMENTATION RULES
==================================================

- Use Streamlit columns for layout:
  - 65% main content
  - 35% chart panel

- Use custom CSS via st.markdown to:
  - style buttons
  - style chat bubbles
  - style cards
  - improve spacing

- Create reusable components:
  - render_hero()
  - render_sidebar()
  - render_chart_panel()
  - render_prompts()
  - render_chat_input()

==================================================
OUTPUT REQUIREMENTS
==================================================

- Update ui/streamlit_app.py
- Apply full redesign
- Keep backend compatibility
- Maintain multi-chat and upload features

At the end explain:
1. how the new UX flow works
2. how hierarchy was improved
3. how chart panel was redesigned
4. how prompts are structured