# E-Commerce Product Recommendation System

A personalized Python-based product recommendation system for e-commerce, built with Streamlit and multiple recommendation algorithms. This project demonstrates collaborative filtering, content-based filtering, matrix factorization, and a deep learning neural recommender in a unified application.

---

## 🌟 Features

- User registration, login, and profile management with SQLite storage.
- Personalized recommendations from multiple engines:
  - User-based collaborative filtering
  - Item-based collaborative filtering
  - Content-based filtering
  - Matrix factorization (SVD)
  - Neural collaborative filtering (NCF)
- Product similarity, trending items, recently viewed items, and category-based recommendations.
- Admin analytics dashboard with model evaluation metrics.
- Automatic dataset initialization and model training on first launch.

---

## 📁 Repository Structure

```
codex/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── banner.png
│   └── logo.png
├── data/
│   ├── interactions.csv
│   ├── products.csv
│   └── users.csv
├── database/
│   └── ecommerce.db
├── models/
│   ├── deep_learning/
│   ├── content_based.pkl
│   ├── item_collaborative_filtering.pkl
│   ├── matrix_factorization.pkl
│   └── user_collaborative_filtering.pkl
└── src/
    ├── collaborative_filtering.py
    ├── content_based_filtering.py
    ├── data_preprocessing.py
    ├── database_helper.py
    ├── deep_recommender.py
    ├── evaluation.py
    ├── matrix_factorization.py
    └── recommendation_engine.py
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, typically `http://localhost:8501`.

---

## 🔧 Notes

- The app uses SQLite for local user and interaction management.
- If required model files are missing, the system will train them automatically.
- The project includes a simple fallback for SVD-based recommendations if the `scikit-surprise` package has installation issues.

---

## 🔐 Example Login

Use a seeded account or create a new user in the application.

- **Username**: `user_u001`
- **Password**: `password`

---

## 📌 GitHub Repository

https://github.com/Laxmiprasannabingi/E-Commerce-Product-Recommendation-System

---

## 📦 Recommended Git Ignore

Files and folders generated at runtime are excluded to keep the repository clean and portable.

