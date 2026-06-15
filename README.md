# 🛡️ Phishing Email Detection Model

A machine learning model built with **Scikit-learn** that classifies emails as **Phishing** or **Safe** using text analysis and URL feature extraction.

---

## 📊 Results

| Model | Accuracy | AUC Score |
|---|---|---|
| Random Forest | 100% | 1.0000 |
| Gradient Boosting | 100% | 1.0000 |
| Logistic Regression | 100% | 1.0000 |

**Best Model: Random Forest**

---

## 🔍 Features Extracted

- **URL Analysis** — suspicious domains, URL count, average URL length
- **Phishing Keywords** — urgent, verify, SSN, credit card, password, etc.
- **Sender Analysis** — suspicious TLDs (.xyz, .tk, .ru), domain length
- **Text Statistics** — caps ratio, exclamation marks, dollar signs, body length
- **TF-IDF Vectors** — 500 unigram + bigram features from subject and body

Total: **531 features** per email

---

## 📁 Project Structure
