# Product Q&A with web scraping, RAG and Llama 3

Answers customer questions about a product from that product's own page. Llama 3, served locally by Ollama, first screens each question against five rejection rules, then answers the approved ones using only the scraped page as context.

I built this as a Summer Intern at Reliance Retail (JioMart), May to July 2024. In that work the system improved answer accuracy by 40%, scored against human-graded answers.

## How it works

```mermaid
flowchart LR
    X["Excel file<br/>product URLs"] --> G["1. Question generation<br/>GPT-3.5 Turbo writes one test question<br/>per URL in 1 of 10 categories"]
    G --> DB[("MySQL table<br/>mytable")]
    DB --> S["2. Scrape the product page<br/>requests + BeautifulSoup"]
    W["Live product page"] --> S
    S --> V{"3. Screen the question<br/>Llama 3 via Ollama<br/>5 rejection rules"}
    V -- "rejected, with reason" --> DB
    V -- "approved" --> A["4. Answer from the page only<br/>Llama 3 via Ollama, temperature 0"]
    A -- "answer" --> DB
    DB --> J["5. Export the table to JSON"]

    subgraph local ["Runs on one machine: Python script, Ollama server, MySQL"]
        G
        DB
        S
        V
        A
        J
    end
```

1. **Question generation.** For each URL in the input Excel file, GPT-3.5 Turbo writes one question of a randomly assigned category, spread evenly across 10 categories: valid product questions, foul language, seller questions, irrelevant, illegal content, personal identity, non-English script, miscellaneous, prohibited content and questions designed to make a model hallucinate. These are synthetic test inputs so the screening step meets every kind of question. The model sees the URL and the category, not the page.
2. **Scraping (the retrieval step).** The script fetches the live product page and extracts title, features, key features, description, product information and the specifications table.
3. **Screening.** Llama 3 checks the question against five rules: foul language, prohibited or illegal content, personal identity details, non-English script (including Hinglish), and seller, delivery, warranty or other non-product topics. A rejected question is stored with its reason.
4. **Answering.** For approved questions, Llama 3 answers politely and concisely from the scraped context only. If the question turns out to be out of context, it returns a fixed sentence instead of guessing.
5. **Output.** URL, question, category, status, rejection reason and answer are stored in MySQL, and the whole table is exported to JSON. The generated questions are also written back to Excel.

## Tech stack

| Part | Tool |
|---|---|
| Language | Python |
| Question generation | OpenAI GPT-3.5 Turbo through LangChain (`langchain-openai`) |
| Screening and answers | Llama 3 on Ollama through LangChain (`langchain-ollama`) |
| Scraping | requests, BeautifulSoup |
| Storage | MySQL (`mysql-connector-python`), pandas, Excel, JSON |

## Run it

1. Install the packages:

   ```bash
   pip install pandas openpyxl requests beautifulsoup4 mysql-connector-python langchain-core langchain-openai langchain-ollama
   ```

2. Install [Ollama](https://ollama.com), run `ollama pull llama3`, and keep Ollama running.
3. Create the MySQL table the script writes to:

   ```sql
   CREATE TABLE mytable (
     urls TEXT, questions TEXT, category TEXT,
     question_status TEXT, rejection_reason TEXT, answers TEXT
   );
   ```

4. Prepare an Excel file with two columns, `urls` and `questions` (the second can be empty).
5. Fill in the settings at the top of `Github Final Code.py`: the OpenAI API key, `file_path` (input Excel), `output_file_path`, the five MySQL settings and the JSON path in `convert_to_json()`. `MYSQL_PORT` is blank in the committed file, so Python will not start until you set it (for example `3306`).
6. Run `python "Github Final Code.py"`.

## Results and limits

- **Result:** in the internship, answer accuracy improved by 40%, scored against human-graded answers. The evaluation data and the grading are not in this repository.
- **Retrieval** is the live product page, not a vector index. That suits single-product questions and would need chunking and an index for long documents.
- **The scraper's selectors** match JioMart product-page markup as of 2024. Other sites need new selectors.
- **Configuration** is hard-coded at the top of the script; there is no command-line interface or `.env` loading.

## Related

[Product Q&A with GPT-3.5 Turbo](https://github.com/saisuseelmohan2003/Automated-Question-Answering-System-Using-Web-Scraping-RAG-and-GPT-3.5-Turbo) is a simpler variant that only answers, using the OpenAI API.

Author: [Sai Suseel Mohan Saride](https://github.com/saisuseelmohan2003) · [Portfolio](https://saisuseelmohan2003.github.io)
