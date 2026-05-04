# AlzheimerAI — React + Django REST API Edition

Full-stack Alzheimer's detection system with:
- **Frontend**: React 18 + React Router v6 + Axios
- **Backend**: Django 3.2 REST API
- **ML**: 7-model Voting Ensemble, NCA-F feature selection, SHAP, LIME

---

## 🏗️ Architecture

```
┌─────────────────────┐     HTTP/JSON      ┌─────────────────────┐
│   React Frontend    │ ◄────────────────► │   Django REST API   │
│   localhost:3000    │      /api/*         │   localhost:8000    │
└─────────────────────┘                    └─────────────────────┘
                                                      │
                                              ┌───────┴───────┐
                                              │  MySQL DB     │
                                              │  ML Models    │
                                              └───────────────┘
```

---

## ⚙️ Setup

### 1. MySQL Database
```sql
CREATE DATABASE alzheimer CHARACTER SET utf8 COLLATE utf8_unicode_ci;
USE alzheimer;
CREATE TABLE register (
    username VARCHAR(100) PRIMARY KEY,
    password VARCHAR(200),
    contact  VARCHAR(20),
    email    VARCHAR(100),
    address  TEXT
);
```

### 2. Backend Setup
```bash
cd backend
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver 8000
```

### 3. Frontend Setup (new terminal)
```bash
cd frontend
npm install
npm start        # Opens on http://localhost:3000
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/auth/login/` | User login |
| POST | `/api/auth/register/` | User registration |
| POST | `/api/auth/logout/` | Logout |
| POST | `/api/dataset/upload/` | Upload CSV dataset |
| GET  | `/api/features/extract/` | Run NCA-F feature extraction |
| GET  | `/api/ml/train/` | Train all 7 models + voting ensemble |
| GET  | `/api/explainability/shap/` | SHAP analysis |
| GET  | `/api/explainability/lime/` | LIME analysis |
| POST | `/api/predict/batch/` | Batch CSV prediction |
| GET  | `/api/predict/single/` | Get feature names |
| POST | `/api/predict/single/` | Single patient prediction |

---

## 📁 Project Structure

```
AlzheimerAI-React/
├── backend/
│   ├── AlzheimerProject/
│   │   ├── settings.py          # Django config + CORS
│   │   └── urls.py              # Root URL → /api/
│   ├── DetectionApp/
│   │   ├── views_api.py         # All ML + API logic
│   │   ├── urls_api.py          # API URL patterns
│   │   └── model_cache/         # Saved trained models
│   ├── manage.py
│   └── requirements.txt
│
└── frontend/
    ├── public/index.html
    ├── package.json
    └── src/
        ├── App.jsx              # Router + protected routes
        ├── api/client.js        # Axios API client
        ├── context/AppContext.jsx
        ├── components/
        │   ├── Sidebar.jsx
        │   ├── Layout.jsx
        │   ├── MetricCard.jsx
        │   ├── DataTable.jsx
        │   └── ChartImage.jsx
        ├── pages/
        │   ├── Landing.jsx
        │   ├── Login.jsx
        │   ├── Register.jsx
        │   ├── Dashboard.jsx
        │   ├── LoadDataset.jsx
        │   ├── FeatureExtraction.jsx
        │   ├── RunML.jsx
        │   ├── SHAPAnalysis.jsx
        │   ├── LIMEAnalysis.jsx
        │   ├── PredictBatch.jsx
        │   └── PredictSingle.jsx
        └── styles/globals.css
```

---

## 🎨 Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend Framework | React 18 |
| Routing | React Router v6 |
| HTTP Client | Axios |
| Styling | Custom CSS (dark medical theme) |
| Fonts | Space Grotesk + JetBrains Mono |
| Icons | Font Awesome 6 |
| Backend | Django 3.2 REST API |
| CORS | django-cors-headers |
| ML | scikit-learn, XGBoost, SHAP |
| Explainability | SHAP + custom LIME implementation |
| Charts | Matplotlib (base64 encoded, served via API) |
| Model Persistence | joblib |
| Database | MySQL via PyMySQL |
