# master_cv.py
"""
MASTER_CV granular y trazable — CV maestro de Isabel Rivadero.

Cada bloque es un diccionario atómico con los campos obligatorios:
    id, category, organization, role_or_title, period, domains, skills, text, verified.

category ∈ {experience, highlight, education, certification, skill}
verified: bool = True (cada bloque se asume verificado contra el CV fuente).
"""

from typing import Final, List, Dict

MASTER_CV: Final[List[Dict]] = [
    # ==================== EXPERIENCIA ====================
    {
        "id": "EXP-METLIFE-01",
        "category": "experience",
        "organization": "MetLife",
        "role_or_title": "Data Scientist Sr / ML Engineer Sr",
        "period": "2026 – present",
        "domains": ["Medical Insurance Claims", "Fraud Prevention", "Risk Analytics"],
        "skills": [
            "BigQuery", "Azure", "Autoencoders", "Isolation Forest", "LOF",
            "XGBoost", "Graph ML", "Agentic AI", "Function/Tool Calling", "MLOps", "Python",
        ],
        "text": (
            "Modernized and productionized legacy medical insurance claims ML systems across BigQuery and "
            "Azure: reverse-engineered existing pipelines, refactored codebases, upgraded dependencies, and "
            "recovered missing model artifacts to restore full model lifecycle and retraining workflows. "
            "Engineered multi-algorithm fraud detection models (Autoencoders, Isolation Forest, LOF, XGBoost) "
            "and a multiclass anomaly-classification approach. Applied bipartite graph analytics to characterize "
            "entity relationships, uncover suspicious behavioral patterns, and identify emerging fraud networks "
            "across medical insurance claims. Architected a custom MLEngineer Copilot using Agentic AI "
            "(orchestrator and domain-specific agents with function/tool calling) to automatically refactor "
            "research notebooks into production-ready modular code."
        ),
        "verified": True,
    },
    {
        "id": "EXP-NARANJAX-01",
        "category": "experience",
        "organization": "Naranja X",
        "role_or_title": "Fraud Prevention Data Scientist Sr",
        "period": "2024 – 2026",
        "domains": [
            "Financial Crime", "Fraud Prevention (credit cards, digital accounts)", "Risk Analytics",
        ],
        "skills": [
            "XGBoost", "Isolation Forest", "Autoencoders", "Model Stacking", "PR-AUC", "PSI",
            "BioCatch", "Visa", "Mastercard", "Python",
        ],
        "text": (
            "Drove R&D, MVP development, and model auditing for credit card and digital account fraud, acting "
            "as the primary technical bridge between Fraud Operations and Advanced Analytics. Built supervised "
            "(XGBoost) and unsupervised (Isolation Forest, Autoencoders) models with model stacking "
            "(clustering + segment-specific classifiers), advocating for imbalanced-classification metrics "
            "(PR-AUC over KS) and population stability monitoring (PSI). Optimized decision-tree cutoff rules "
            "and risk thresholds for vendor tools (BioCatch, Visa, Mastercard) based on financial loss/gain "
            "trade-offs, reducing false positives and operational friction without sacrificing fraud capture."
        ),
        "verified": True,
    },
    {
        "id": "EXP-ABINBEV-01",
        "category": "experience",
        "organization": "AB InBev",
        "role_or_title": "Data Scientist Sr",
        "period": "2023 – 2024",
        "domains": ["B2B E-commerce", "NLP", "Recommendation Systems"],
        "skills": [
            "NLP", "Cosine Similarity", "PySpark", "Azure", "Data Governance", "Data Quality", "MLOps",
        ],
        "text": (
            "Designed NLP-based recommendation engines using Cosine Similarity for global B2B e-commerce "
            "platform challenges, achieving top performance in the technical selection challenge. Engineered "
            "large-scale PySpark features and production pipelines on Microsoft Azure to process massive "
            "transactional datasets feeding central ML models across regional channels. Ensured enterprise data "
            "governance, high data quality, and scalability across global analytics and ML deployment workflows."
        ),
        "verified": True,
    },
    {
        "id": "EXP-ESOLUTIONS-01",
        "category": "experience",
        "organization": "Esolutions",
        "role_or_title": "Data Scientist Ssr",
        "period": "2021 – 2023",
        "domains": ["Banking (Bancor)", "Churn Prediction", "Speech Analytics", "NLP"],
        "skills": [
            "XGBoost", "Speech-to-Text", "Whisper", "BETO", "NLP", "FastAPI", "Docker", "MongoDB", "AWS",
            "Python",
        ],
        "text": (
            "Served as sole Data Scientist driving end-to-end R&D for a major regional bank (Bancor): designed, "
            "trained, validated, and deployed an XGBoost churn and digital channel migration API to predict "
            "customer behavior and drive web-to-mobile adoption. Architected an internal Speech Analytics "
            "orchestrator processing call center audio via custom text preprocessing, denoising pipelines, "
            "Google Speech-to-Text, and OpenAI Whisper API. Implemented advanced NLP solutions including Spanish "
            "transformer fine-tuning (BETO), topic modeling, sentiment analysis, and semantic similarity engines "
            "exposed via FastAPI, Docker, MongoDB, and AWS."
        ),
        "verified": True,
    },
    {
        "id": "EXP-FAMAF-01",
        "category": "experience",
        "organization": "FaMAF - Universidad Nacional de Córdoba",
        "role_or_title": "Paid Technical Lead & Mentor",
        "period": "2022 – 2022",
        "domains": ["Education", "Mentoring", "Time Series", "Applied ML"],
        "skills": ["Mentoring", "Time Series", "EDA", "Supervised ML", "Unsupervised Learning", "Python"],
        "text": (
            "Led and mentored cross-functional student teams through the year-long Post-Graduate Diploma in "
            "Data Science, guiding architectural choices, methodological decisions, and end-to-end pipeline "
            "execution for a unified capstone project. Designed a specialized Time Series & Applied ML track on "
            "gender-based violence and harassment data during COVID-19, guiding statistical hypothesis testing "
            "(seasonality, structural breaks, anomaly detection) from EDA to final thesis defense. Structured "
            "practical coursework across EDA, Supervised ML, and Unsupervised Learning on the same unified "
            "dataset, culminating in a production-ready capstone and final thesis defense."
        ),
        "verified": True,
    },
    # ==================== HIGHLIGHTS (logros trazables) ====================
    {
        "id": "HIGHLIGHT-METLIFE-01",
        "category": "highlight",
        "organization": "MetLife",
        "role_or_title": "MLEngineer Copilot (Agentic AI)",
        "period": "2026 – present",
        "domains": ["Agentic AI", "MLOps", "Medical Insurance Claims"],
        "skills": ["Agentic AI", "Function/Tool Calling", "Orchestrator", "Domain-specific agents", "Python"],
        "text": (
            "Architected a custom MLEngineer Copilot using Agentic AI (orchestrator and domain-specific agents "
            "with function/tool calling) to automatically refactor research notebooks into production-ready "
            "modular code."
        ),
        "verified": True,
    },
    {
        "id": "HIGHLIGHT-METLIFE-02",
        "category": "highlight",
        "organization": "MetLife",
        "role_or_title": "Multi-algorithm fraud detection (Autoencoders, Isolation Forest, LOF, XGBoost)",
        "period": "2026 – present",
        "domains": ["Fraud Prevention", "Risk Analytics", "Anomaly Detection"],
        "skills": ["Autoencoders", "Isolation Forest", "LOF", "XGBoost", "Multiclass anomaly classification"],
        "text": (
            "Engineered multi-algorithm fraud detection models (Autoencoders, Isolation Forest, LOF, XGBoost) "
            "and a multiclass anomaly-classification approach that distinguishes complementary anomaly profiles "
            "to support automated claims risk assessment."
        ),
        "verified": True,
    },
    {
        "id": "HIGHLIGHT-METLIFE-03",
        "category": "highlight",
        "organization": "MetLife",
        "role_or_title": "Bipartite graph analytics for fraud networks",
        "period": "2026 – present",
        "domains": ["Fraud Prevention", "Graph ML", "Insurance Analytics"],
        "skills": ["Bipartite graph analytics", "Graph ML", "Behavioral pattern detection", "Python"],
        "text": (
            "Applied bipartite graph analytics to characterize entity relationships, uncover suspicious "
            "behavioral patterns, and identify emerging fraud networks across medical insurance claims."
        ),
        "verified": True,
    },
    {
        "id": "HIGHLIGHT-NARANJAX-01",
        "category": "highlight",
        "organization": "Naranja X",
        "role_or_title": "Stacking XGBoost / Isolation Forest / Autoencoders con PR-AUC y PSI",
        "period": "2024 – 2026",
        "domains": ["Financial Crime", "Fraud Prevention", "Model Evaluation"],
        "skills": ["XGBoost", "Isolation Forest", "Autoencoders", "Model Stacking", "PR-AUC", "PSI", "Python"],
        "text": (
            "Built supervised (XGBoost) and unsupervised (Isolation Forest, Autoencoders) models with model "
            "stacking (clustering + segment-specific classifiers), advocating for imbalanced-classification "
            "metrics (PR-AUC over KS) and population stability monitoring (PSI)."
        ),
        "verified": True,
    },
    {
        "id": "HIGHLIGHT-NARANJAX-02",
        "category": "highlight",
        "organization": "Naranja X",
        "role_or_title": "Optimización de umbrales de riesgo (BioCatch, Visa, Mastercard)",
        "period": "2024 – 2026",
        "domains": ["Financial Crime", "Risk Analytics", "Vendor Management"],
        "skills": ["BioCatch", "Visa", "Mastercard", "Decision-tree cutoff rules", "Risk thresholds", "Python"],
        "text": (
            "Optimized decision-tree cutoff rules and risk thresholds for vendor tools (BioCatch, Visa, "
            "Mastercard) based on financial loss/gain trade-offs, reducing false positives and operational "
            "friction without sacrificing fraud capture."
        ),
        "verified": True,
    },
    {
        "id": "HIGHLIGHT-ABINBEV-01",
        "category": "highlight",
        "organization": "AB InBev",
        "role_or_title": "Recomendadores NLP con Cosine Similarity (B2B e-commerce)",
        "period": "2023 – 2024",
        "domains": ["B2B E-commerce", "NLP", "Recommendation Systems"],
        "skills": ["NLP", "Cosine Similarity", "Recommendation engines", "Python"],
        "text": (
            "Designed NLP-based recommendation engines using Cosine Similarity for global B2B e-commerce "
            "platform challenges, achieving top performance in the technical selection challenge."
        ),
        "verified": True,
    },
    {
        "id": "HIGHLIGHT-ABINBEV-02",
        "category": "highlight",
        "organization": "AB InBev",
        "role_or_title": "Pipelines PySpark a gran escala en Microsoft Azure",
        "period": "2023 – 2024",
        "domains": ["Data Engineering", "Big Data", "Data Governance"],
        "skills": ["PySpark", "Azure", "Data Governance", "Data Quality", "MLOps"],
        "text": (
            "Engineered large-scale PySpark features and production pipelines on Microsoft Azure to process "
            "massive transactional datasets feeding central ML models across regional channels. Ensured "
            "enterprise data governance, high data quality, and scalability across global analytics and ML "
            "deployment workflows."
        ),
        "verified": True,
    },
    {
        "id": "HIGHLIGHT-ESOLUTIONS-01",
        "category": "highlight",
        "organization": "Esolutions",
        "role_or_title": "API XGBoost de churn y migración digital (Bancor)",
        "period": "2021 – 2023",
        "domains": ["Banking", "Churn Prediction", "API"],
        "skills": ["XGBoost", "Churn prediction", "Digital channel migration", "API", "Python"],
        "text": (
            "Designed, trained, validated, and deployed an XGBoost churn and digital channel migration API to "
            "predict customer behavior and drive web-to-mobile adoption."
        ),
        "verified": True,
    },
    {
        "id": "HIGHLIGHT-ESOLUTIONS-02",
        "category": "highlight",
        "organization": "Esolutions",
        "role_or_title": "Speech Analytics con Whisper / Speech-to-Text",
        "period": "2021 – 2023",
        "domains": ["Speech Analytics", "NLP", "Call Center"],
        "skills": ["Speech-to-Text", "Whisper", "Text preprocessing", "Denoising pipelines", "Python"],
        "text": (
            "Architected an internal Speech Analytics orchestrator processing call center audio via custom text "
            "preprocessing, denoising pipelines, Google Speech-to-Text, and OpenAI Whisper API."
        ),
        "verified": True,
    },
    {
        "id": "HIGHLIGHT-ESOLUTIONS-03",
        "category": "highlight",
        "organization": "Esolutions",
        "role_or_title": "NLP en español (BETO), topic modeling, sentimientos, similitud semántica",
        "period": "2021 – 2023",
        "domains": ["NLP", "Spanish NLP", "FastAPI", "AWS"],
        "skills": ["BETO", "Topic modeling", "Sentiment analysis", "Semantic similarity", "FastAPI", "Docker", "MongoDB", "AWS"],
        "text": (
            "Implemented advanced NLP solutions including Spanish transformer fine-tuning (BETO), topic modeling, "
            "sentiment analysis, and semantic similarity engines exposed via FastAPI, Docker, MongoDB, and AWS."
        ),
        "verified": True,
    },
    # ==================== EDUCACIÓN ====================
    {
        "id": "EDU-FAMAF-01",
        "category": "education",
        "organization": "FaMAF - Universidad Nacional de Córdoba",
        "role_or_title": "B.S. Double Bachelor's Degree in Computer Science & Applied Mathematics (On Hold)",
        "period": "2021 – present",
        "domains": ["Computer Science", "Applied Mathematics", "Algorithms", "Numerical analysis", "NLP research"],
        "skills": ["Algorithms", "Software engineering", "Low-level programming", "Numerical analysis", "Probability", "Mathematical modeling"],
        "text": (
            "Rigorous academic curriculum focused on advanced algorithms, software engineering, low-level "
            "programming, numerical analysis, probability, and mathematical modeling applied to NLP research."
        ),
        "verified": True,
    },
    {
        "id": "EDU-UGR-01",
        "category": "education",
        "organization": "UGR - Universidad del Gran Rosario",
        "role_or_title": "B.S. Data Science",
        "period": "2025 – present",
        "domains": ["Data Science", "Data Engineering", "Machine Learning", "AI Governance"],
        "skills": ["Data engineering", "Machine learning", "AI governance"],
        "text": (
            "Complementing practical industry expertise with formal degree specialization in end-to-end data "
            "engineering, machine learning, and AI governance."
        ),
        "verified": True,
    },
    # ==================== CERTIFICACIONES (incluye diplomaturas) ====================
    {
        "id": "CERT-ISO-01",
        "category": "certification",
        "organization": "ISO/IEC 42001:2023",
        "role_or_title": "Formación de Auditores Internos de Sistemas de Gestión de Inteligencia Artificial",
        "period": "–",
        "domains": ["AI Governance", "AI Risk Analytics", "ISO/IEC 42001"],
        "skills": ["AI Governance", "ISO/IEC 42001:2023", "AI auditing"],
        "text": (
            "Formación de Auditores Internos de Sistemas de Gestión de Inteligencia Artificial (ISO/IEC 42001:2023)."
        ),
        "verified": True,
    },
    {
        "id": "CERT-IBM-01",
        "category": "certification",
        "organization": "IBM",
        "role_or_title": "Certificado Profesional de RAG and Agentic AI | Generative AI Engineering",
        "period": "–",
        "domains": ["RAG", "Agentic AI", "Generative AI"],
        "skills": ["RAG", "Agentic AI", "Generative AI Engineering"],
        "text": (
            "Certificado Profesional de IBM RAG and Agentic AI | IBM Generative AI Engineering | Ingeniería de IA."
        ),
        "verified": True,
    },
    {
        "id": "CERT-MLOPS-01",
        "category": "certification",
        "organization": "Generative AI Engineering with LLMs",
        "role_or_title": "MLOps Specialization",
        "period": "–",
        "domains": ["LLMOps", "MLOps", "LLMs"],
        "skills": ["LLMOps", "MLOps", "Large Language Models"],
        "text": (
            "Programa Especializado Generative AI Engineering with LLMs | MLOps Specialization."
        ),
        "verified": True,
    },
    {
        "id": "CERT-DEEPLEARNING-01",
        "category": "certification",
        "organization": "deeplearning.ai",
        "role_or_title": "LLMOps & Large Language Models with Semantic Search",
        "period": "–",
        "domains": ["LLMOps", "Semantic Search", "Large Language Models"],
        "skills": ["LLMOps", "Semantic search", "Large Language Models"],
        "text": (
            "LLMOps & Large Language Models with Semantic Search — deeplearning.ai."
        ),
        "verified": True,
    },
    {
        "id": "CERT-DUKE-IBM-01",
        "category": "certification",
        "organization": "Duke University / IBM",
        "role_or_title": "AI Product Management | IBM Machine Learning | Data Engineering Foundations",
        "period": "–",
        "domains": ["AI Product Management", "Machine Learning", "Data Engineering"],
        "skills": ["AI Product Management", "Machine Learning", "Data Engineering"],
        "text": (
            "IBM Machine Learning | AI Product Management (Duke Univ.) | Data Engineering Foundations (IBM)."
        ),
        "verified": True,
    },
    {
        "id": "CERT-UDEMY-01",
        "category": "certification",
        "organization": "Udemy",
        "role_or_title": "Deployment of Machine Learning Models | Big Data y Spark Ingeniería de Datos con Python y PySpark",
        "period": "–",
        "domains": ["ML Deployment", "Big Data", "PySpark"],
        "skills": ["ML model deployment", "Big Data", "PySpark", "Data Engineering with Python"],
        "text": (
            "Deployment of Machine Learning Models (Udemy) | Big Data y Spark Ingeniería de Datos con Python y PySpark."
        ),
        "verified": True,
    },
    {
        "id": "CERT-DIP-01",
        "category": "certification",
        "organization": "FaMAF - UNC",
        "role_or_title": "Diploma in Data Science, Machine Learning, and Their Applications",
        "period": "–",
        "domains": ["Data Science", "Machine Learning"],
        "skills": ["Data Science", "Machine Learning"],
        "text": (
            "Diploma in Data Science, Machine Learning, and Their Applications (FaMAF - UNC)."
        ),
        "verified": True,
    },
    {
        "id": "CERT-DIP-02",
        "category": "certification",
        "organization": "FCE - UNC",
        "role_or_title": "Diploma in Data Science, Artificial Intelligence and Applications in Economy and Finances",
        "period": "–",
        "domains": ["Data Science", "AI", "Economy and Finances"],
        "skills": ["Data Science", "AI", "Applications in Economy and Finances"],
        "text": (
            "Diploma in Data Science, Artificial Intelligence and Applications in Economy and Finances (FCE - UNC)."
        ),
        "verified": True,
    },
    {
        "id": "CERT-DIP-03",
        "category": "certification",
        "organization": "FCE - UNC",
        "role_or_title": "Diplomatura en Prevención del Fraude Financiero y Digital",
        "period": "–",
        "domains": ["Fraud Prevention", "Financial Crime", "Digital Fraud"],
        "skills": ["Fraud Prevention", "Financial Crime", "Digital Fraud"],
        "text": (
            "Diplomatura en Prevención del Fraude Financiero y Digital (FCE - UNC)."
        ),
        "verified": True,
    },
    {
        "id": "CERT-DIP-04",
        "category": "certification",
        "organization": "FCE - UNC",
        "role_or_title": "Diplomatura en Gestión de Riesgos No Financieros",
        "period": "–",
        "domains": ["Risk Management", "Non-financial Risks"],
        "skills": ["Risk Management", "Non-financial Risks"],
        "text": (
            "Diplomatura en Gestión de Riesgos No Financieros (FCE - UNC)."
        ),
        "verified": True,
    },
    # ==================== SKILLS ====================
    {
        "id": "SKILL-TECH-01",
        "category": "skill",
        "organization": "Isabel Rivadero (self-reported)",
        "role_or_title": "Technical & AI skills",
        "period": "Current",
        "domains": ["Technical", "AI"],
        "skills": [
            "Python", "PySpark", "Machine Learning", "NLP", "AI Agents", "Agentic Systems",
            "Tool/Function Calling", "LLMOps", "MLOps", "Speech-to-Text", "OpenAI API", "Whisper",
            "BETO", "RAG", "XGBoost", "Docker", "FastAPI",
        ],
        "text": (
            "Python, PySpark, Machine Learning, NLP, AI Agents, Agentic Systems, Tool/Function Calling, LLMOps, "
            "MLOps, Speech-to-Text, OpenAI API, Whisper, BETO, RAG, XGBoost, Docker, FastAPI."
        ),
        "verified": True,
    },
    {
        "id": "SKILL-DOMAIN-01",
        "category": "skill",
        "organization": "Isabel Rivadero (self-reported)",
        "role_or_title": "Domain & Risk skills",
        "period": "Current",
        "domains": ["Domain", "Risk"],
        "skills": [
            "Financial Crime", "Fraud Prevention", "Risk Analytics", "Anomaly Detection",
            "Insurance Analytics", "AI Cybersecurity", "AI Governance (ISO/IEC 42001)",
        ],
        "text": (
            "Financial Crime, Fraud Prevention (2+ yrs), Risk Analytics, Anomaly Detection (Autoencoders, "
            "Isolation Forest, LOF, Graph ML), Insurance Analytics, AI Cybersecurity, AI Governance (ISO/IEC 42001)."
        ),
        "verified": True,
    },
    {
        "id": "SKILL-LANG-01",
        "category": "skill",
        "organization": "Isabel Rivadero (self-reported)",
        "role_or_title": "Languages",
        "period": "Current",
        "domains": ["Languages"],
        "skills": ["Spanish (Native)", "English (Full professional proficiency)"],
        "text": "Spanish (Native), English (Full professional proficiency).",
        "verified": True,
    },
]

__all__ = ["MASTER_CV"]
