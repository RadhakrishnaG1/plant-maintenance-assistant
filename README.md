# 🏭 Plant Maintenance Assistant: Agentic RAG with LangGraph

An AI assistant for factory maintenance technicians. You ask it about a machine problem, and it checks the machine's live status, looks up the fix in the equipment manuals (with page citations), checks spare-part stock, and can raise a work order, but only after a supervisor approves it.

I built it to learn how to make LLM applications that are reliable enough for a shop floor, where a made-up answer is a safety risk.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RadhakrishnaG1/plant-maintenance-assistant/blob/main/maintenance_assistant.ipynb)

---

## Demo

**Diagnosing an alarm.** The agent combines live machine data with the manual's troubleshooting steps:

![Agent diagnosing an alarm](images/demo_diagnosis.png)

**Supervisor approval.** The agent pauses before creating a work order and waits for Approve/Reject:

![Approval buttons](images/demo_approval.png)

**Self-correcting search.** The first search found nothing useful, so the graph rewrote the query and searched again:

![RAG trace](images/rag_trace_v2.png)

---

## What it can do

- **Answer from the manuals only**, with page citations like `[compressormanual.pdf p.52]`
- **Say "Not found in the manuals"** instead of guessing when the answer isn't there
- **Check live machine status** (alarm, temperature, oil level)
- **Check spare-part stock** in the plant store
- **Raise work orders**, with a **human-in-the-loop** supervisor approval step
- **Remember the conversation**, so follow-ups like "do we have the parts for that?" work

---

## How it works

### Overall architecture

```mermaid
flowchart LR
    T[Technician] --> UI[Gradio chat UI]
    UI --> A[Agent<br/>Gemini + tools]
    A --> S[get_machine_status]
    A --> P[check_spare_part_stock]
    A --> W[create_work_order<br/>⏸ supervisor approval]
    A --> M[search_manuals]
    M --> G[Self-correcting<br/>RAG graph]
    G --> C[(Chroma<br/>vector DB)]
```

- **The agent** (LangChain `create_agent`) decides which tools to call for each question.
- **`search_manuals`** runs my custom **LangGraph** RAG pipeline (below).
- **Memory** comes from a LangGraph checkpointer (one `thread_id` per conversation).
- **The approval step** uses LangGraph's `interrupt()`. The agent stops, saves its state, and continues only when a supervisor clicks Approve or Reject.
- Machine status and inventory are **mock tools** (Python dictionaries). In a real plant they would call the SCADA and ERP/SAP systems.

### The self-correcting RAG graph

Plain RAG trusts whatever the search returns. My graph checks its own work:

```mermaid
flowchart TD
    S([Start]) --> R[retrieve<br/>top 8 chunks]
    R --> GR[grade_docs<br/>LLM keeps only relevant chunks]
    GR -->|relevant chunks found| GEN[generate<br/>answer with citations]
    GR -->|nothing relevant, attempts < 2| RW[rewrite_query<br/>use manual-style terms]
    RW --> R
    GR -->|nothing relevant twice| NF[give_up<br/>'Not found in the manuals']
    GEN --> CHK[check_grounded<br/>is every claim in the sources?]
    CHK --> E([End])
    NF --> E
```

1. **retrieve:** search Chroma for the 8 most similar chunks.
2. **grade_docs:** the LLM checks which chunks actually help (all 8 in one call, to save API quota).
3. **rewrite_query:** if nothing is relevant, rewrite the question in the manual's language and search again (max 2 attempts).
4. **generate:** answer only from the kept chunks, with citations.
5. **check_grounded:** a second check that every claim is supported. If not, a warning is added.
6. **give_up:** if two searches find nothing, say "Not found in the manuals" instead of making something up.

### Indexing the manuals

PDF → pages (blank pages removed) → chunks of 800 characters with 150 overlap → embeddings (`all-MiniLM-L6-v2`, runs locally for free) → Chroma. Each chunk keeps its file name and page number, which is what makes citations possible.

---

## Results

I made a test set of 8 questions with known answers and page numbers taken from the compressor manual (7 answerable + 1 out-of-scope question). I measured each stage separately so I could tell *where* a failure happens:

| Metric | Result |
|---|---|
| Retrieval hit rate (right page found by the first search) | **71%** (5/7) |
| Answer accuracy | **88%** (7/8) |
| Citation accuracy (right page cited) | **86%** (6/7) |

**The interesting part:** answer accuracy is *higher* than retrieval hit rate. In plain RAG that can't happen. Here, the query-rewrite loop rescued a question the first search missed (the safety valve setting). Full results: [`eval_results.csv`](eval_results.csv)

---

## Problems I ran into (and what I did)

- **Retrieval misses.** Some answers came back "Not found" even though the manual had the info. I printed the retrieved chunks to check whether it was a search problem or an LLM problem, then raised `k` and added the grading + query-rewrite loop.
- **My hallucination check flagged refusals.** The grounding checker marked "Not found in the manuals" as unsupported and added a warning to it. I made the check skip refusals, since a refusal makes no claims.
- **Irrelevant safety warnings.** My prompt said "put safety warnings first", so the model added unrelated warnings. I changed it to "only warnings that directly relate to the question".
- **Free-tier rate limits (15 requests/min).** The agent makes several LLM calls per question, so I grade all chunks in one call, handle rate-limit errors in the UI, and pause between evaluation questions.
- **Similar text, different context.** The manual mentions oil level in three places. For a general question, retrieval picked the rule for running the compressor *on a slope*. This is the one wrong answer in my evaluation.

---

## Limitations and next steps

- The test set is small (8 questions). A real evaluation needs 50+ questions, ideally written with technicians.
- The evaluation uses keyword matching, which is crude. Next step: **LLM-as-a-judge** or a framework like RAGAS.
- Tables in PDFs get flattened into plain text, which hurts troubleshooting tables. A better PDF parser would help.
- Machine status and inventory are mocks. Next step: connect to real plant systems.
- Add metadata filters (search only the manual for the machine being asked about).

---

## Tech stack

Python · LangChain · LangGraph · Google Gemini (3.5 Flash-Lite) · ChromaDB · Hugging Face sentence-transformers · Gradio · pandas

---

## How to run it

1. Click **Open in Colab** above.
2. Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com).
3. Download the manuals (links below) and put them in a `manuals` folder in Google Drive (`MyDrive/MaintenanceAssistant/manuals`), or upload them directly in Colab.
4. Run the first cell, then **Runtime → Restart session**, then run the rest of the cells in order. Paste your API key when asked.

## Manuals used

The manuals are not included in this repo because they belong to their manufacturers. Download them here:

- Ingersoll-Rand P185 portable air compressor: Operation & Maintenance Manual
- [Haas Mill Operator's Manual (2009)](https://www.haascnc.com/content/dam/haascnc/en/service/manual/operator/english---mill-operator's-manual---2009.pdf)
