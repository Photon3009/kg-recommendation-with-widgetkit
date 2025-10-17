# Quick Start Guide - Job Recommendation System Backend

## 🚀 Start the Backend API

### Method 1: Using Uvicorn (Recommended)
```bash
cd backend
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### Method 2: Direct Python
```bash
cd backend
python app.py
```

### Access the API
- **API Base URL**: `http://localhost:8000`
- **Swagger Docs**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## ✅ Health Check
```bash
curl http://localhost:8000/health
```

Expected response:
```json
{"status": "healthy", "service": "job-recommendation-api"}
```

## 📋 Prerequisites

1. **Neo4j Database Running**
   - URI: `bolt://localhost:7687` (or your Neo4j instance)
   - Username & Password configured

2. **Environment Variables**
   Create `.env` file in `backend/` directory:
   ```bash
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USERNAME=neo4j
   NEO4J_PASSWORD=your_password
   NEO4J_DATABASE=neo4j

   # OpenAI (or other LLM)
   LLM_MODEL_CONFIG_OPENAI-GPT-4O=gpt-4o,your_openai_api_key

   # Embedding Model
   EMBEDDING_MODEL=all-MiniLM-L6-v2
   ```

3. **Python Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🧪 Test the API

### 1. Upload a Job Description
```bash
curl -X POST "http://localhost:8000/api/v1/jobs/upload?model=openai-gpt-4o" \
  -F "file=@sample_job.pdf"
```

### 2. Upload a Resume
```bash
curl -X POST "http://localhost:8000/api/v1/candidates/upload?model=openai-gpt-4o" \
  -F "file=@sample_resume.pdf"
```

### 3. Get Recommendations
```bash
# List candidates to get candidate_id
curl http://localhost:8000/api/v1/candidates

# Get job recommendations for a candidate
curl "http://localhost:8000/api/v1/recommendations/jobs/{candidate_id}"
```

## 🔧 Troubleshooting

### Port Already in Use
```bash
# Use a different port
uvicorn app:app --reload --port 8001
```

### CORS Issues
The API is configured to allow all origins (`*`) for development.
Update in production in `app.py`.

### Neo4j Connection Failed
- Verify Neo4j is running
- Check credentials in `.env`
- Test connection: `neo4j://localhost:7687`

## 📚 API Documentation

Once running, visit:
- **Interactive Swagger UI**: http://localhost:8000/docs
- **ReDoc Documentation**: http://localhost:8000/redoc

All endpoints are documented with request/response schemas!
