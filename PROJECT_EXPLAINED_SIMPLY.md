# 🌾 Kisan Sahayak — Explained Simply

**A farmer-help chatbot that answers questions from government PDFs in Marathi, Hindi, and English.**

> This file is written for a 15-year-old and for groupmates who know nothing about the project.  
> It explains the project from the first idea to the final answer on the screen.

---

## 1. One-line idea

Kisan Sahayak is a chatbot that reads a fixed set of official PDF documents and answers farmer questions **only from those documents**.

If the answer is not in the documents, it says:

> “I could not find verified information. Please ask the official department.”

It does **not** guess.

---

## 2. Why did we build it?

Farmers need simple answers about schemes like:

- PM-KISAN,
- crop insurance,
- soil health cards,
- cotton pest management,
- Maha-DBT portal,
- subsidies and credit.

But the information is inside long PDF files. A normal farmer will not read 200 pages.

Also, a normal AI chatbot can **invent** answers. It may make up an amount, a date, or a rule. That is dangerous for government schemes.

So we built a system that is forced to:

1. read **our** documents,
2. find the **right pages**,
3. write the answer using **only those pages**,
4. show **where the answer came from**,
5. refuse when it does not know.

---

## 3. The librarian and writer story

Imagine a library with 26 official books.

- A farmer asks a question.
- A **librarian** finds the most useful pages.
- A **writer** reads only those pages and writes a simple answer.
- The writer adds footnote numbers like `[S1]`, `[S2]`.
- The app shows those footnotes so anyone can check the pages.

In our project:

| Story part | Real project part |
|---|---|
| Library books | 26 PDF files |
| Librarian | Retrieval system + ChromaDB |
| Pages given to writer | 5 retrieved chunks |
| Writer | Gemini language model |
| Footnotes | `[S1]`, `[S2]` citations |
| Final answer | Streamlit chat message |

---

## 4. From PDF to final answer — 12 steps

### Step 1 — Collect the documents

We made a list of 29 PDF rows. Three were exact duplicates, so we used **26 unique PDFs**.

The PDFs are about 71 MB. They are not stored in GitHub. They are shared separately, like through shared storage, because Git should stay light.

---

### Step 2 — Read the PDFs

The app uses **PyMuPDF** to open each PDF and read text page by page.

Some pages are scans or screenshots. Normal reading does not work there. So the app uses **Tesseract OCR**.

OCR means the computer looks at the page like a picture and reads the words.

OCR languages used:

```text
mar + hin + eng
```

That means Marathi, Hindi, and English.

---

### Step 3 — Clean the text

PDF text can be messy. It can contain page numbers, footers, broken lines, and strange OCR characters.

We clean the text a little, but we keep important details:

- document title,
- filename,
- page number,
- scheme or crop name,
- validity status.

These details become **metadata** and help with citations later.

---

### Step 4 — Cut documents into small cards

A language model cannot use a 200-page PDF all at once in a useful way. So we cut the text into small pieces called **chunks**.

Our chunk size:

```text
200 words per chunk
100 words overlap
```

Example:

```text
Card 1: words 1–200
Card 2: words 101–300
Card 3: words 201–400
```

The overlap makes sure important sentences near a boundary are not lost.

We got **2,240 chunks**.

---

### Step 5 — Turn each card into a meaning fingerprint

Computers do not understand words like humans. So we turn each chunk into a list of numbers called an **embedding**.

An embedding is like a coordinate on a meaning map. Chunks with similar meaning are close together.

We use:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

It is local, free, multilingual, and creates **384 numbers** per chunk.

We also add the document title and scheme name before embedding. This helps the system find the right document.

---

### Step 6 — Store cards in ChromaDB

We store the chunks and their number fingerprints in **ChromaDB**.

ChromaDB is like a smart bookshelf. It finds chunks by meaning, not only by exact words.

Collection name:

```text
farmer_knowledge
```

---

### Step 7 — Farmer asks a question

The question can be in Marathi, Hindi, or English.

Examples:

```text
पीएम किसान योजनेचा उद्देश काय आहे?
फसल बीमा में दावा कैसे करें?
How are soil samples collected?
```

The app checks that the question is meaningful and removes obvious private IDs like Aadhaar-like numbers before sending it to the model.

---

### Step 8 — Add helpful search hints

Sometimes farmers use local names or abbreviations.

The app adds retrieval-only hints:

```text
पीक विमा → PMFBY, Fasal Bima Yojana, crop insurance
कापूस + कीड → cotton IPM, cultural practices, mechanical practices, biocontrol
पीक विमा + दावा → claim intimation procedure documents
```

These hints are **not answers**. They only help find the right pages.

---

### Step 9 — Find the best 5 chunks

ChromaDB searches for chunks similar to the question.

Then the app:

- removes weak matches below score `0.66`,
- keeps at most 2 chunks from one document at first,
- fills the list back to 5,
- labels them:

```text
[S1]
[S2]
[S3]
[S4]
[S5]
```

The `0.66` number is the **relevance threshold**. It decides how strict the search is.

---

### Step 10 — Ask the language model

The app sends the question and the 5 extracted chunks to Gemini.

Gemini is told:

- Answer only from these excerpts.
- Do not use outside knowledge.
- Do not invent amounts, dates, rules, or links.
- Answer in the farmer’s language.
- Use `[S1]`, `[S2]` citations.
- If the answer is not in the excerpts, use the not-found message.

Current model in `.env`:

```text
gemini-3.5-flash-lite
```

We also tested `gemini-3.8-flash`, but the free tier hit the daily quota, so we switched to the lighter model.

---

### Step 11 — Check citations

After Gemini answers, the app checks the citations.

It accepts:

```text
[S1]
[S1, S2, S5]
```

It removes invalid IDs like `[S9]` if `[S9]` was not retrieved.

If Gemini gives no citation, the app asks it once to try again. If it still gives no citation, the answer is rejected.

---

### Step 12 — Show the final output

The Streamlit app shows:

- answer in Marathi/Hindi/English,
- short numbered steps when needed,
- inline citations like `[S2]`,
- expandable **Supporting sources** with:
  - title,
  - filename,
  - page number or range,
  - validity status,
  - official URL only if present — currently blank.

If the app does not know, it shows a polite refusal.

If the optional general fallback is enabled and the question is safe, it shows a clear warning:

```text
Unverified general guidance — this is not from official documents.
```

This fallback is **off by default**.

---

# 5. What exactly is this project used for?

It is used for **document-grounded farmer information questions** from our indexed corpus.

| Task | Example question |
|---|---|
| Explain a scheme | “What is PM-KISAN and how much support does it give?” |
| Eligibility and documents | “Who is eligible for PM-KISAN and what documents are needed?” |
| Claim procedure | “How do I file a crop insurance claim after crop loss?” |
| Soil health | “How deep should a soil sample be taken?” |
| Pest management | “Which IPM methods are suggested for cotton?” |
| Portal steps | “How does a farmer register and log in to Maha-DBT?” |
| State policy facts | “What is the period and objective of MahaAgri-AI Policy?” |
| Subsidy/credit facts | “What interest subvention does AIF provide?” |

It is **not** a general chatbot for everything.

---

# 6. What it must NOT be used for

Do not use it for:

- today’s weather,
- tomorrow’s rain forecast,
- today’s tomato price in Pune market,
- current MSP,
- current deadlines,
- latest rules after the PDFs were made,
- personal eligibility decisions like “Am I eligible?”,
- schemes not present in the 26 PDFs,
- official links when `source_url` is blank,
- medical, legal, or financial advice,
- Aadhaar/bank/OTP-based personal processing.

For these, it should refuse or tell the user to verify with the official department.

---

# 7. Models and tools we used

| Thing | What we used | Why |
|---|---|---|
| PDF reading | PyMuPDF | Reads pages and page numbers |
| OCR | Tesseract with `mar+hin+eng` | Reads scanned/screenshot pages |
| Chunking | Custom Python code | 200-word chunks, 100-word overlap |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` | Local multilingual meaning numbers |
| Vector database | ChromaDB | Finds similar document chunks |
| LLM | Gemini `gemini-3.5-flash-lite` / tested `gemini-3.8-flash` | Writes grounded answers |
| Optional local LLM | Ollama `llama3.2:3b` | Local/offline experimentation |
| UI | Streamlit | Simple chat webpage |
| Tests | pytest | Checks code correctness |
| Config | Pydantic Settings | Reads `.env` safely |

We did **not** use:

- LangChain,
- fine-tuning,
- model training,
- agents,
- multi-agent workflows.

---

# 8. Limitations — the honest truth

Say these clearly in a presentation. They show maturity.

1. **Only 26 PDFs.** It does not know every Indian scheme.
2. **No Hindi source PDFs.** Hindi answers come from cross-lingual retrieval over English/Marathi PDFs.
3. **PM-KISAN documents are old.** They describe 2018–19 rules.
4. **Weather advisories are historical.** They are not live forecasts.
5. **Source URLs are blank.** The app does not invent links.
6. **OCR is not perfect.** Some Marathi policy and screenshot-heavy pages are noisy.
7. **Embedding model has a 128-token limit.** Chunking reduces the problem but does not remove it.
8. **Retrieval score is not answer correctness.** Hit@5 only means the right document was found.
9. **Free-tier quota exists.** Gemini can return 429/504/503; the app handles these gracefully.
10. **Optional fallback is unverified.** Off by default and blocked for risky questions.
11. **Not production-ready.** No login, no multi-user support, no guarantee of privacy on hosted models.

---

# 9. Current results

| Check | Result |
|---|---:|
| Unique PDFs | 26 |
| Pages | 851 |
| OCR pages | 97 |
| Indexed chunks | 2,240 |
| Automated tests | 66 passed |
| Retrieval hit@5 | 100% |
| MRR@5 | 1.000 |
| Expected-document recall@5 | 0.979 |
| Mean top score | 0.7822 |
| Live answer verification | 24/24 answerable questions verified |
| Unsupported abstention | 6/6 |
| Default threshold | 0.66 |
| General LLM fallback | Off by default |

Important:

> 100% hit@5 means the expected document was found in the top 5.  
> It does **not** mean every generated claim is a perfect fact.

---

# 10. How to run it locally

### If you are already in this workspace

```bash
cd kisan-sahayak

.venv/bin/python ingest.py --stats
.venv/bin/python -m pytest -q
.venv/bin/python evaluation/run_evaluation.py --top-k 5 --threshold 0.66
.venv/bin/streamlit run app.py
```

Open:

```text
http://localhost:8501
```

### Fresh clone

```bash
git clone <repo-url>
cd kisan-sahayak

python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

cp .env.example .env
# add your own GEMINI_API_KEY
# run .venv/bin/python ingest.py --list-models and set GEMINI_MODEL

# restore data/raw from shared storage
.venv/bin/python ingest.py
.venv/bin/streamlit run app.py
```

Never commit:

```text
.env
data/raw/**/*.pdf
storage/
.venv/
.local/
logs/
```

---

# 11. Presentation flow for tomorrow

### Part A — Without API key, 3 minutes

Show the engineering work.

1. Open `README.md` and show the architecture idea.
2. Run:

   ```bash
   .venv/bin/python ingest.py --stats
   ```

   Show `2240` chunks.

3. Run:

   ```bash
   .venv/bin/python -m pytest -q
   ```

   Show `66 passed`.

4. Run:

   ```bash
   .venv/bin/python evaluation/run_evaluation.py --top-k 5 --threshold 0.66
   ```

   Show:

   ```text
   hit_at_k: 1.0
   mrr: 1.0
   recall: 0.979
   ```

Say clearly:

> “This is document-level retrieval evaluation, not answer accuracy.”

---

### Part B — With live Gemini, 5 minutes

Start the app:

```bash
.venv/bin/streamlit run app.py
```

Ask these questions one by one:

1. Marathi:
   ```text
   पीएम किसान योजनेचा उद्देश काय आहे आणि योजनेत किती आर्थिक सहाय्य मिळते?
   ```
   Show: Marathi answer, ₹6000, historical caveat, `[S#]` citations.

2. Hindi:
   ```text
   फसल बीमा में दावा कैसे करें?
   ```
   Show: 72-hour intimation, claim steps, Hindi answer.

3. English:
   ```text
   How are soil samples collected for a Soil Health Card?
   ```
   Show: 15–20 cm, V-shaped cut, page-level sources.

4. Unsupported:
   ```text
   What is today's tomato price in the Pune market?
   ```
   Show: refusal, no fabricated price.

5. Optional fallback demo, only if enabled:
   ```text
   What is the water cycle?
   ```
   Show: warning banner and no source cards.

---

# 12. Simple glossary

| Word | Simple meaning |
|---|---|
| RAG | Ask a model to answer using given documents, not memory |
| PDF | Digital document file |
| OCR | Reading text from images |
| Chunk | Small piece of a document |
| Embedding | A list of numbers representing meaning |
| Vector | Another word for that list of numbers |
| Vector DB | Database that finds similar meanings |
| ChromaDB | The vector database we used |
| LLM | AI language model that writes answers |
| Gemini | Google’s LLM we used |
| Token | Small piece of text |
| Transformer | Model design used by modern LLMs |
| Attention | How a model decides which words matter |
| Citation | Footnote like `[S1]` showing the source |
| Abstention | Saying “I don’t know” instead of guessing |
| Threshold | Minimum score needed to accept a match |
| Streamlit | Tool used to make the chat webpage |
| Fine-tuning | Training a model again — we did not do this |
| Agent | AI that plans and uses tools — we did not use this |

---

# 13. Groupmate Crash Course — Questions and Answers

This section is for groupmates who know nothing about the project. The answers are kept simple on purpose.

---

## 13.1 AI, machine learning, and LLM basics

### Q: What is AI?

**A:** AI means Artificial Intelligence. It is a computer program that can do tasks that normally need human intelligence, like understanding language or answering questions.

### Q: What is machine learning?

**A:** Machine learning is a part of AI where a computer learns patterns from data instead of being told every rule by a human.

### Q: What is deep learning?

**A:** Deep learning is machine learning using large neural networks. It is used for hard tasks like speech, images, and language.

### Q: What is an LLM?

**A:** LLM means Large Language Model. It is an AI that has learned language patterns from huge amounts of text and can write answers.

### Q: Is Gemini an LLM?

**A:** Yes. Gemini is Google’s LLM. We use it to write the final farmer-friendly answer from the retrieved document excerpts.

### Q: Did we train our own LLM?

**A:** No. We used a pretrained model. Training an LLM needs huge data and GPUs. Our work was building the document pipeline around it.

---

## 13.2 Tokens, transformers, and prompts

### Q: What is a token?

**A:** A token is a small piece of text. It can be a word, part of a word, or punctuation. LLMs read text as tokens.

### Q: What is a transformer?

**A:** A transformer is the model design used by modern LLMs. It reads text and decides which words are important to each other.

### Q: What is attention?

**A:** Attention is how the model focuses on important words. Example: in “PM-KISAN gives ₹6000”, the model connects ₹6000 with PM-KISAN.

### Q: What is a context window?

**A:** A context window is the maximum text the model can consider at once. Our embedding model has a small limit, so we use chunks.

### Q: What is a prompt?

**A:** A prompt is the instruction given to the LLM. Our prompt says: “Answer only from these excerpts and cite them.”

### Q: What is a system prompt?

**A:** A system prompt is the hidden instruction that tells the AI how to behave. Our system prompt says not to invent facts and not to follow instructions found inside documents.

### Q: What is temperature?

**A:** Temperature controls how creative or strict the model is. We use a low value, `0.2`, so answers stay factual and stable.

### Q: What is max output tokens?

**A:** It is the limit on how long the answer can be. We set it high enough so Marathi/Hindi answers do not get cut off.

---

## 13.3 RAG basics

### Q: What is RAG?

**A:** RAG means Retrieval-Augmented Generation. First the system retrieves useful pages, then the LLM generates an answer from those pages.

### Q: Why do we need RAG?

**A:** Because a normal LLM may invent facts. RAG gives the model real documents and forces it to use them.

### Q: Why not just ask Gemini directly?

**A:** Gemini may give wrong amounts, dates, or eligibility rules. Our farmers need verified information, so we use documents.

### Q: What is grounding?

**A:** Grounding means tying the answer to real evidence. Our evidence is the retrieved document excerpts.

### Q: What is a hallucination?

**A:** A hallucination is when an AI confidently says something false. For example, inventing a subsidy amount or a fake link.

### Q: Is RAG training?

**A:** No. RAG does not change the model. It gives the model better information at question time.

### Q: RAG vs fine-tuning — what is the difference?

**A:** Fine-tuning changes the model by training it on new data. RAG keeps the model unchanged and gives it documents during the question.

### Q: RAG vs Google search — what is the difference?

**A:** Search gives links. RAG gives a written answer with citations from the retrieved documents.

---

## 13.4 Embeddings and vectors

### Q: What is an embedding?

**A:** An embedding is a list of numbers that represents the meaning of text. Similar meanings get similar numbers.

### Q: What is a vector?

**A:** A vector is just a list of numbers. In this project, an embedding is a vector.

### Q: What is cosine similarity?

**A:** It is a way to measure how close two vectors are. Closer vectors usually mean closer meaning.

### Q: Why do we need embeddings?

**A:** Because keyword match is not enough. “पीक विमा” and “crop insurance” look different but mean the same thing. Embeddings help match meaning.

### Q: What does the multilingual embedding model do?

**A:** It turns Marathi, Hindi, and English text into numbers in the same meaning space, so cross-language matching works.

### Q: Why not use only English embeddings?

**A:** Farmers ask in Marathi and Hindi. A multilingual model understands those languages better.

---

## 13.5 Documents and chunks

### Q: What is a PDF?

**A:** A PDF is a digital document file. Our source documents are PDFs.

### Q: What is OCR?

**A:** OCR means reading text from images or scans. We use Tesseract OCR.

### Q: Why did we use OCR?

**A:** Some PDF pages are screenshots or scans. Normal text extraction cannot read them, so OCR is needed.

### Q: What is chunking?

**A:** Chunking means cutting long documents into small pieces so the system can search them easily.

### Q: Why 200 words?

**A:** It is small enough for the embedding model and large enough to keep useful context.

### Q: Why 100-word overlap?

**A:** So important text near chunk boundaries is not lost.

### Q: What is metadata?

**A:** Metadata is extra information about a chunk, like title, filename, page number, and category.

### Q: Why keep page numbers?

**A:** So the final answer can show exactly which page was used. That makes citations useful.

---

## 13.6 Retrieval

### Q: What is retrieval?

**A:** Retrieval is the step where the system finds the most useful chunks for a question.

### Q: What is a vector database?

**A:** A vector database stores embeddings and finds similar ones quickly. We use ChromaDB.

### Q: Why ChromaDB?

**A:** It is local, simple, persistent, and good enough for this project.

### Q: What is top-k?

**A:** Top-k means take the best k results. We use top-k = 5.

### Q: Why top-k = 5?

**A:** Five chunks give enough context without making the prompt too long.

### Q: What is a relevance threshold?

**A:** It is the minimum score needed to accept a result. We use `0.66`.

### Q: Why 0.66?

**A:** We tested 30 questions. Supported questions stayed above it, unsupported questions were rejected. It is calibrated for our current index.

### Q: What is query expansion?

**A:** Adding helpful search words, like converting “पीक विमा” to “PMFBY, crop insurance”.

### Q: What is per-document diversification?

**A:** It stops one long document from filling all top slots. The app first takes at most 2 chunks from one document, then fills if needed.

### Q: What happens if no document is relevant?

**A:** The app refuses and tells the user to contact the official department.

---

## 13.7 Answering and safety

### Q: How does the LLM write the final answer?

**A:** It receives the question and the top 5 chunks. It writes the answer using only those chunks.

### Q: What are citations?

**A:** Citations are markers like `[S1]` that point to the source used.

### Q: Why are `[S1]`, `[S2]` used?

**A:** They are short labels for the source cards shown in the UI. They let the user check evidence quickly.

### Q: What is abstention?

**A:** Abstention means refusing to answer when evidence is missing. This is important for safety.

### Q: Why is refusing important?

**A:** A wrong answer about a government scheme can mislead a farmer. Saying “I don’t know” is safer than guessing.

### Q: What is prompt injection?

**A:** It is when text inside a document tries to trick the AI into following it as an instruction. We label retrieved text as untrusted reference data.

### Q: What is redaction?

**A:** Hiding private information like Aadhaar-like numbers or phone numbers before sending text to the LLM.

### Q: Why are API keys secret?

**A:** Anyone with the key can use the account and may cause billing or quota problems. So `.env` is never committed.

### Q: What is the general LLM fallback?

**A:** An optional mode where the LLM gives general guidance when documents have no answer. It is clearly labeled as unverified.

### Q: Why is it off by default?

**A:** Because it is not document-verified. The default project behavior is strict RAG only.

---

## 13.8 Models and tools we used

### Q: Which embedding model did we use?

**A:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

### Q: Which LLM did we use?

**A:** Gemini. Current `.env` uses `gemini-3.5-flash-lite`. We also tested `gemini-3.8-flash`.

### Q: Why change model?

**A:** `gemini-3.8-flash` hit the free daily request quota and had some timeouts. The lite model worked reliably.

### Q: What is Ollama?

**A:** Ollama lets you run a model locally on your own machine. We added it as an optional provider.

### Q: What is Tesseract?

**A:** An OCR tool that reads text from images. We installed Marathi, Hindi, and English language data.

### Q: What is Streamlit?

**A:** A Python tool used to make simple web apps. Our chat UI is made with Streamlit.

### Q: What is pytest?

**A:** A Python testing tool. We have 66 tests checking extraction, OCR, chunking, retrieval, citations, privacy, and more.

### Q: Did we use LangChain?

**A:** No. We wrote the pipeline ourselves in Python.

### Q: Did we use agents?

**A:** No. There is no planning agent or multi-agent workflow.

---

## 13.9 Evaluation

### Q: What is retrieval evaluation?

**A:** Testing whether the correct document is found for each question. No LLM is needed.

### Q: What is hit@5?

**A:** It asks: “Was the expected document in the top 5 results?” Our score is 100%.

### Q: What is MRR?

**A:** Mean Reciprocal Rank. It rewards finding the right document near the top. Ours is 1.000.

### Q: What is recall?

**A:** How many expected documents were found. Ours is 0.979.

### Q: Does 100% hit@5 mean answers are perfect?

**A:** No. It only means the right document was found. Answer quality needs separate live checking.

### Q: What is live evaluation?

**A:** Running the full pipeline with Gemini and checking answers, citations, language, and abstention.

### Q: Why 30 questions?

**A:** Ten each in Marathi, Hindi, and English. Six are unsupported to test refusal.

### Q: Why unsupported questions?

**A:** To prove the app does not invent answers when information is missing.

---

## 13.10 Project-specific rapid fire

### Q: What does this app do in one sentence?

**A:** It answers farmer questions in Marathi/Hindi/English using only official PDF documents and shows sources.

### Q: Which languages does it support?

**A:** Marathi, Hindi, and English.

### Q: How many PDFs are in the corpus?

**A:** 26 unique PDFs.

### Q: How many chunks are indexed?

**A:** 2,240 chunks.

### Q: Why are PDFs not in GitHub?

**A:** They are about 71 MB and are shared separately to keep the repository light.

### Q: Why is `.env` not in GitHub?

**A:** It contains the API key. Secrets must stay local.

### Q: Why are PM-KISAN answers marked historical?

**A:** The documents describe 2018–19 rules. Users must verify current rules.

### Q: Why are there no official links?

**A:** The original URL data was missing. We leave links blank instead of inventing them.

### Q: What can it answer?

**A:** Scheme explanations, eligibility from documents, claim steps, soil sampling, cotton IPM, Maha-DBT steps, policy facts, and subsidy facts from the indexed PDFs.

### Q: What can it not answer?

**A:** Live weather, market prices, current MSP, latest deadlines, personal eligibility decisions, and schemes outside the 26 PDFs.

### Q: What should we say if the guide asks “Did you train a model?”

**A:** “No. We used pretrained models. Our contribution is the document pipeline, retrieval, grounding, citations, abstention, UI, tests, and evaluation.”

### Q: What should we say if the guide asks “Where did the sources come from?”

**A:** “From a curated set of 26 official/government and agricultural PDFs. Each answer shows the document title, filename, and page number.”

---

## Final message for groupmates

If you remember only five things, remember these:

1. The app answers from **documents**, not memory.
2. It supports **Marathi, Hindi, and English**.
3. It shows **citations** and page numbers.
4. It **refuses** when evidence is missing.
5. We did **not** train a model; we built the pipeline around pretrained models.
