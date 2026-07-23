# Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

**Bachelor's Thesis Project**  
*Jakub Lůčný*  
*BUT FIT*    
*3.5.2026*

---

## Table of Contents

1. [Abstract](#abstract)
2. [Installation & Usage](#installation--usage)
3. [Implementation](#implementation)
4. [Evaluation](#evaluation)
5. [Project Structure](#project-structure)

---

## Abstract

The thesis focuses on processing historical parish register records to facilitate user search and subsequent analysis. The proposed solution is a chatbot capable of conversing in natural language and generating responses based exclusively on the available records. To retrieve relevant context for these responses, an agentic RAG system is employed, combining large language models with the text-to-SQL method. On a custom-built test suite, the implemented system achieves nearly 90 % accuracy using only open-source language models, while the deployment of commercial models offers potential for further quality improvements. The resulting solution enables regular users without specialized IT or genealogical expertise to quickly locate specific records or obtain statistical overviews of the history of a given area.

---


## Installation & Usage
The application is publicly available at: https://genealogychatbot-4rcnf8gzkvcf2mgutfwicc.streamlit.app/ (note: it is hosted on a free tier, so responses may be slower than when running locally).
If you want to run the app locally, follow the steps below.

### Prerequisites

- Python 3.11+
- SQLite3
- API keys for LLM providers (if using):
   - Google AI API key
   - Groq API key
   - GPT/OpenAI API key

### Installation

1. **Create and activate virtual environment**:
   ```bash
   python -m venv genealogy_venv
   source genealogy_venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Create local version of the SQL database**:
   ```bash
   python create_sql_db.py
   ```

4. **Set up your API keys**:
   ```bash
   cp .env.example .env
   # Add your API keys into .env
   ```

5. **Check your configuration in `config/runtime.py`**:  
   Select the correct model providers (google, groq, gpt, and local are supported).  
   Key settings:
   ```python
   SQL_LLM_PROVIDER = "gpt"      # SQL generation provider
   NLP_LLM_PROVIDER = "groq"     # Routing and answer generation
   LOCAL_LLM_URL = "http://localhost:9876/v1"
   GEMINI_MODEL = "gemma-3-27b-it"  # Specific model you want to use
   ```

6. **Start the Streamlit chat interface**:
   ```bash
   streamlit run chatbot.py
   ```

The application will be available at `http://localhost:8501`


### Using Local LLM Models

To use local models via vLLM (following previous step **4**):  
(Example usage when running XiYan-SQL model from HuggingFace)

1. **Install vLLM**:
   ```bash
   pip install vllm hf
   ```

2. **Download model from HuggingFace**:
   ```bash
   mkdir -p model--gguf
   hf download mradermacher/XiYanSQL-QwenCoder-32B-2504-GGUF XiYanSQL-QwenCoder-32B-2504.Q4_K_M.gguf
    --local-dir ./model--gguf
   ```

3. **Start the vLLM server**:
   ```bash
   XiYan_start_server.sh   # Update with your model path and settings first
   ```

4. Follow with previous step **5** and update `config/runtime.py` to use `SQL_LLM_PROVIDER = "local"`

---


## Implementation

| Component | Technology |
|-----------|-----------|
| **Frontend** | Streamlit |
| **Backend** | Python 3.11+ |
| **Database** | SQLite3 |
| **LLMs** | Google Gemini, Groq, GPT/OpenAI, vLLM (local) |
| **API Communication** | Python requests library |


### AI acknowledgment
GitHub Copilot was utilized as a development assistant during this project. Its use was limited to generating initial boilerplate code and providing suggestions for code structure, which were subsequently manually refined, refactored, and integrated into the final logic. Additionally, the tool assisted in code review, debugging, and identifying potential error patterns. All architectural decisions, core logic, and final debugging were verified and executed solely by the author.

---


## Evaluation

The system was evaluated using custom datasets present in `evaluation/`. On those datasets it achieved the following results:

| Component | LLM | Accuracy | % |
|-----------|----------|-----------|--------|
| Router | Gemma 3 | 42/45 | 93.33 |
| Specialized Agents | XiYan-SQL | 32/33 | 96.97 |
| General Agent | XiYan-SQL | 34/39 | 87.18 |
| **Overall System** | **Gemma 3 + XiYan-SQL** | **64/72** | **88.89** |

---


## Project Structure

```
Genealogy_chatbot/
├── chatbot.py                      # Streamlit entry point
├── config/                         # Configuration and prompt templates
├── core/                           # Core pipeline, parsing, SQL, and client code
├── ui/                             # Streamlit UI modules
│
├── evaluation/                     # Evaluation scripts and datasets
│
├── dataset_preprocessing/          # Data preparation tools
│
├── create_sql_db.py                # Database initialization script
├── matrikyFrelichov.xlsm           # Source genealogical data
├── requirements.txt                # Python dependencies
├── .env.example                    # Example environment configuration
└── README.md                       # This file
```

---


## License

This work is licensed under the MIT License.
