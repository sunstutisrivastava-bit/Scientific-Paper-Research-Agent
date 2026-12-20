# 🔬 Scientific Paper Research Agent

### An AI-powered research assistant for intelligent scientific literature discovery, analysis, and research generation.





\


---

## 📌 Overview

**Scientific Paper Research Agent** is an AI-powered research application designed to simplify and streamline scientific literature research.

Built with Python, LangGraph, Google Gemini, FastAPI, and CORE API, it combines an intelligent agentic workflow with an interactive web interface to automate research planning, scientific paper retrieval, document analysis, and information extraction.

Instead of manually navigating multiple research papers, users can submit a research query and let the agent coordinate the research process, analyze relevant literature, evaluate its findings, and generate structured research outputs.

The application also provides an interactive environment to review research plans, refine generated results, and create downloadable research documents.

## ✨ Key Features

### 🧠 Intelligent Research Agent

- Understands research queries and identifies research objectives.
- Determines research type, area, focus, and anticipated outcomes.
- Generates structured research plans.
- Coordinates multiple research stages through an agentic workflow.

### 📚 Scientific Literature Discovery

- Integrates with the CORE API for academic paper retrieval.
- Searches for relevant scientific literature.
- Downloads and processes research documents.
- Extracts information for further analysis.

### 🔄 LangGraph-Based Workflow

- State-based agent orchestration.
- Conditional routing between workflow stages.
- Structured outputs for different research phases.
- Iterative evaluation with a configurable judge limit.
- Research progress streaming.

### 🌐 Interactive Web Application

- Clean web interface for submitting research queries.
- Live research progress and phase visualization.
- Research planning and modification.
- Iterative research enhancement.
- Creation, modification, and downloading of research files.

### 📄 Research Document Generation

- Generate Markdown (`.md`) documents.
- Generate Word (`.docx`) documents.
- Create and modify research outputs through the interface.
- Download generated documents.

### 🛠️ Monitoring & Reliability

- Dedicated system diagnostics page.
- Gemini and CORE API connectivity checks.
- Dependency and package-version checks.
- Tool-calling verification.
- API request timeouts and error handling.

### 🗂️ Research History

- Access previously generated research answers.
- Browser-based history storage.

---

## 🏗️ System Architecture

The application consists of an agent backend, external research services, and a web interface.

```mermaid
flowchart TD
    A[User Research Query] --> B[FastAPI Web Application]
    B --> C[LangGraph Research Agent]

    C --> D[Decide]
    D --> E[Plan]
    E --> F[Search]

    F --> G[CORE API]
    G --> H[Paper Retrieval]

    H --> I[Document Processing]
    I --> J[Research Analysis]

    J --> K[Evaluation]
    K -->|Refine| J
    K -->|Accepted| L[Conclusion]

    L --> M[Final Research Output]
    M --> N[Markdown / DOCX Generation]
    N --> O[Website Download]
```

## ⚙️ Research Workflow

The agent follows a structured workflow to process research queries:

| Stage    | Responsibility                                               |
| -------- | ------------------------------------------------------------ |
| Decide   | Understands the query and identifies the research direction. |
| Plan     | Develops a structured research plan.                         |
| Search   | Searches scientific literature using CORE API.               |
| Analyze  | Extracts and analyzes relevant research information.         |
| Review   | Evaluates the generated research output.                     |
| Conclude | Develops research conclusions and insights.                  |
| Finalize | Organizes the final output and generates research documents. |

The workflow uses LangGraph state management and conditional transitions to coordinate the research process.

---

## 🖥️ Application Pages

### 1. Research

The primary workspace for interacting with the research agent.

- Submit research queries.
- Track research phases and progress.
- Review and modify research plans.
- Refine research through iterative feedback.
- Create, modify, and download research documents.

### 2. Workflow

Provides visibility into the agent's internal structure.

- View the LangGraph workflow.
- Explore available tools.
- Inspect prompts loaded from the running code.

### 3. System Check

Validates the application's core integrations.

- Python dependency and version checks.
- Google Gemini connectivity.
- CORE API connectivity.
- Tool-calling tests.

### 4. History

Provides access to previously generated research answers stored in the browser.

---

## 🛠️ Technology Stack

| Category             | Technologies                           |
| -------------------- | -------------------------------------- |
| Programming Language | Python                                 |
| Agent Orchestration  | LangGraph                              |
| LLM Framework        | LangChain                              |
| Language Model       | Google Gemini                          |
| Backend              | FastAPI                                |
| Research Database    | CORE API                               |
| Data Validation      | Pydantic                               |
| Frontend             | Project web interface                  |
| Document Processing  | PDF extraction and document generation |
| Output Formats       | Markdown, DOCX                         |

---

## 📁 Project Structure

```text
Scientific-Paper-Research-Agent/
│
├── backend/
│   ├── agent.py
│   ├── main.py
│   ├── requirements.txt
│   ├── .env.example
│   └── outputs/
│
├── frontend/
│   └── Website source files
│
├── README.md
├── LICENSE
└── .gitignore
```

*The frontend folder and other paths should reflect your actual repository structure.*

---

## 🚀 Getting Started

### Prerequisites

Make sure you have:

- Python 3.10–3.12
- Git
- Google Gemini API key
- CORE API key

### 1. Clone the Repository

```bash
git clone https://github.com/sunstutisrivastava-bit/Scientific-Paper-Research-Agent
```

```bash
cd scientific-paper-research-agent
```

### 2. Navigate to Backend

```bash
cd backend
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file using the provided example:

**Windows:**

```bash
copy .env.example .env
```

**Linux/macOS:**

```bash
cp .env.example .env
```

Add your API credentials:

```env
GEMINI_API_KEY=your_gemini_api_key
CORE_API_KEY=your_core_api_key
```

API resources:

- [Google AI Studio – Gemini API](https://aistudio.google.com/)
- [CORE API Documentation](https://core.ac.uk/services/api)

### 6. Start the Application

Run the FastAPI server:

```bash
uvicorn main:app --reload
```

### 7. Access the Website

Open your browser and visit:

[**http://localhost:8000**](http://localhost:8000)

Start with the **System Check** page to verify the integrations, then navigate to **Research** to begin.

---

## 🔐 Security

- Keep API keys in environment variables.
- Never commit `.env` files.
- Do not upload private credentials or sensitive research documents.
- Configure `ACCESS_CODE` when exposing the application publicly.
- Review generated files before publishing them.

---

## 🔧 Engineering Highlights

Some important implementation decisions:

- Migrated the original notebook-based research agent into a FastAPI-backed web application.
- Added a separate streaming interface for displaying research progress.
- Integrated a memory checkpointer and planning-stage pause for the web workflow.
- Improved CORE API and paper-download request handling with timeouts.
- Added handling for document extraction and API response errors.
- Corrected graph initialization order to ensure the final tools node is included in the compiled workflow.
- Added browser-based research history and downloadable document generation.

---

## 🔮 Future Enhancements

- Advanced citation extraction and reference management.
- Improved scientific paper relevance ranking.
- Support for additional academic research databases.
- Persistent research history and session management.
- Enhanced research evaluation and verification.
- More advanced research visualization.

---

## 👩‍💻 Author

**Sunstuti Srivastava**

B.Tech – Information Technology

[GitHub](https://github.com/sunstutisrivastava-bit)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---


