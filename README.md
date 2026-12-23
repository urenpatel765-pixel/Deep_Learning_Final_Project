# 🧠 Deep Learning Practical 6 — Transformer-Based NLP

<p align="center">
  <b>Sentiment Analysis • Text Summarization • Text Generation • Model Evaluation</b>
</p>

<p align="center">
  A practical NLP project exploring pretrained Transformer models, sentiment classification, sequence truncation, inference performance, and hallucination risks.
</p>

---

## 📌 Project Overview

This project demonstrates the practical application of pretrained Transformer models for Natural Language Processing (NLP).

The practical evaluates a pretrained DistilBERT sentiment classifier on a sample of 200 IMDB movie reviews, analyzes classification performance, studies the effect of input sequence length, measures inference cost, and explores text generation using GPT-2.

It also implements a reusable mini NLP toolkit that combines sentiment analysis, summarization, token inspection, and long-input handling.

## 🎯 Objectives

- Evaluate a pretrained Transformer sentiment classification model.
- Calculate Accuracy, Precision, Recall, and F1-score.
- Visualize classification performance using a confusion matrix.
- Investigate the effect of sequence truncation.
- Measure Transformer inference cost at different input lengths.
- Explore factual text generation and hallucination risks.
- Develop a reusable mini NLP toolkit.
- Identify practical limitations of pretrained Transformer models.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Pretrained Transformer models |
| Hugging Face Datasets | Dataset loading and management |
| DistilBERT | Sentiment classification |
| T5-Small | Text summarization |
| GPT-2 | Text generation |
| NumPy | Numerical operations |
| Pandas | Data processing and CSV exports |
| Scikit-learn | Classification metrics |
| Matplotlib | Data visualization |
| Jupyter Notebook | Experiment execution and documentation |

## 🤖 Models Used

### 1. DistilBERT — Sentiment Analysis

**Model:** `distilbert/distilbert-base-uncased-finetuned-sst-2-english`

Used to classify movie reviews as positive or negative and evaluate sentiment prediction performance.

### 2. T5-Small — Text Summarization

**Model:** `google-t5/t5-small`

Used to demonstrate automatic text summarization as part of the mini NLP toolkit.

### 3. GPT-2 — Text Generation

**Model:** `openai-community/gpt2`

Used to generate text continuations and explore factual accuracy and hallucination risks.

## 📂 Project Structure

```text
Deep-Learning-Practical-6/
│
├── DEEP_LEARNING_PROJECT_6.py
├── Deep_Learning_Final_Project.ipynb
├── Deep_Learning_Final_Project.html
├── DEEP_LEARNING_PROJECT_6_Report.pdf
├── requirements.txt
├── README.md
│
└── Task6_Professional_Outputs/
    ├── README_Task6_Professional_Outputs.md
    ├── TASK6_RESULTS_OVERVIEW.md
    ├── baseline_evaluation_metrics.csv
    ├── baseline_sentiment_predictions.csv
    ├── classification_report.csv
    ├── final_evaluation_summary.csv
    ├── imdb_200_reviews.csv
    ├── sentiment_predictions_200.csv
    ├── sentiment_metrics.csv
    ├── sentiment_metrics_chart.png
    ├── sentiment_confusion_matrix.png
    ├── imdb_sentiment_distribution.png
    ├── sequence_length_comparison.csv
    ├── sequence_length_performance.png
    ├── truncation_analysis.csv
    ├── truncation_counts.csv
    ├── truncation_summary.csv
    ├── truncation_comparison.png
    ├── forward_pass_benchmark.csv
    ├── forward_pass_benchmark.png
    ├── inference_benchmark.csv
    ├── model_loading_summary.csv
    ├── environment_details.csv
    ├── gpt2_generation_factuality.csv
    ├── gpt2_factual_generation_review.csv
    ├── mini_toolkit_demo.csv
    ├── long_input_handling.csv
    ├── edge_case_testing.csv
    ├── input_handling_tests.csv
    └── generated_file_list.csv
```

## 📊 Task 6 — Model Evaluation

The project evaluates DistilBERT on 200 IMDB movie reviews.

### Recorded Baseline Results

| Metric | Result |
|---|---:|
| Dataset Size | 200 Reviews |
| Accuracy | 86.50% |
| Precision | 86.14% |
| Recall | 87.00% |
| F1-Score | 86.57% |
| Sentiment Runtime | 23.57 Seconds |
| Model Loading Time | 5.05 Seconds |
| Execution Device | CPU |

These values are transcribed from the recorded notebook execution output. Results may vary depending on the model version, preprocessing, hardware, and dataset selection.

## 📈 Experiments Performed

### Sentiment Classification
- Load a pretrained DistilBERT model.
- Process IMDB movie reviews.
- Generate sentiment predictions.
- Calculate evaluation metrics.
- Visualize results using a confusion matrix.

### Sequence Length & Truncation Analysis
- Investigate different maximum sequence lengths.
- Compare context retention and model performance.
- Analyze the effect of truncation on input processing.
- Examine computational cost at different input lengths.

### Transformer Inference Benchmark
- Measure inference execution time.
- Record model loading time.
- Examine the computational requirements of Transformer models.

### GPT-2 Text Generation & Factuality
- Generate text continuations from prompts.
- Explore factual accuracy and hallucination risks.
- Review generated claims against reliable references.

### Mini NLP Toolkit
The reusable toolkit demonstrates:

- Sentiment analysis
- Text summarization
- Token counting
- Truncation detection
- Long text handling
- Empty and edge-case input handling

## 📦 Generated Outputs

The project includes a Task 6 output package containing CSV report structures, experiment summaries, visualizations, environment information, model details, and file verification documentation.

**Note:** Some CSVs are structured templates where raw experiment data was not available during packaging. Actual review-level predictions, confusion matrix counts, per-sequence-length timings, and truncation measurements should be populated by executing the notebook.

## 🚀 Installation & Execution

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**macOS / Linux**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

`Deep_Learning_Final_Project.ipynb`

Run the notebook cells in order. Model and dataset downloads require an internet connection.

## ⚙️ Environment

The recorded experiment environment includes:

- Python 3.13.7
- PyTorch 2.15.0+cpu
- Transformers 5.27.1
- Datasets 5.2.0
- NumPy 2.3.2
- Pandas 2.3.1
- Scikit-learn 1.8.0
- CPU Execution
- Random Seed: 42

## ⚠️ Limitations

- DistilBERT was pretrained and fine-tuned on SST-2, which differs from the IMDB review dataset.
- Reviews may contain sarcasm, mixed sentiment, and complex opinions.
- Performance depends on preprocessing, model versions, and the selected review sample.
- Inference time varies with hardware and runtime conditions.
- GPT-2 generated text may contain inaccurate or unsupported information.
- Factual generation requires human verification against reliable sources.
- Sequence truncation can remove important contextual information.

## 🎓 Learning Outcomes

Through this practical, the following concepts were explored:

- Pretrained Transformer model evaluation
- Sentiment classification metrics
- Confusion matrix interpretation
- Sequence truncation and context retention
- Transformer inference cost
- Text summarization and generation
- Hallucination risks in generative AI
- Reusable NLP toolkit development
- Practical limitations of pretrained models

## 👨‍💻 Author

**Student Name:** Patel Uren Bhupendrabhai  
**Course:** MCA  
**Roll Number:** 11396  

## 📜 Academic Project

Deep Learning Practical 6  
Task 6 — Mini Application & Model Evaluation

---

<p align="center">
  <b>Built with Python, PyTorch, and Hugging Face Transformers</b>
</p>
