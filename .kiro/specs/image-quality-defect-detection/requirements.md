# Requirements Document

## Introduction

The Image Quality & Defect Detection App is a locally-runnable system that analyzes uploaded images for quality issues using classical computer vision and lightweight machine learning (OpenCV + scikit-learn). It detects blur, exposure problems, noise, and corruption, assigns an overall quality score, and persists results for historical review. The system is composed of a FastAPI backend, a React frontend, and a trained RandomForestClassifier, all deployable via Docker Compose with no external AI/vision APIs required.

## Glossary

- **System**: The complete Image Quality & Defect Detection application
- **Analyzer**: The backend component responsible for feature extraction and model inference
- **Feature_Extractor**: The component that computes image quality metrics (Laplacian variance, HSV histogram, high-frequency energy, entropy)
- **Classifier**: The RandomForestClassifier trained on synthetically degraded images
- **Trainer**: The pipeline component that generates synthetic training data and trains the Classifier
- **API**: The FastAPI backend service exposing HTTP endpoints
- **Frontend**: The React single-page application for image upload and result display
- **Database**: The SQLite database managed via SQLAlchemy
- **Quality_Score**: An integer from 0 to 100 representing overall image quality
- **Quality_Label**: One of the three string values: `ACCEPTABLE`, `DEGRADED`, or `DEFECTIVE`
- **Issue**: A detected quality problem with a type, severity, and confidence score
- **Severity**: One of the string values: `LOW`, `MEDIUM`, or `HIGH`
- **Confidence**: A float in [0.0, 1.0] representing the Classifier's predicted probability for an issue class
- **Analysis_Record**: A persisted result in the Database containing filename, timestamp, Quality_Score, Quality_Label, issues list, and raw features
- **Defect_Type**: One of: `BLUR`, `UNDEREXPOSURE`, `OVEREXPOSURE`, `NOISE`, `CORRUPTION`

---

## Requirements

### Requirement 1: Feature Extraction

**User Story:** As a developer, I want the system to extract quantifiable image quality metrics, so that the Classifier has consistent, meaningful inputs for inference.

#### Acceptance Criteria

1. WHEN a valid image is provided, THE Feature_Extractor SHALL compute the Laplacian variance of the image as the blur metric.
2. WHEN a valid image is provided, THE Feature_Extractor SHALL compute HSV brightness histogram statistics (mean and standard deviation of the V channel) as the exposure metric.
3. WHEN a valid image is provided, THE Feature_Extractor SHALL compute high-frequency energy via a high-pass filter as the noise metric.
4. WHEN a valid image is provided, THE Feature_Extractor SHALL compute the pixel-level Shannon entropy as the corruption metric.
5. THE Feature_Extractor SHALL return all four metrics as a structured feature vector for every successfully decoded image.
6. IF an image file cannot be decoded by OpenCV, THEN THE Feature_Extractor SHALL raise a corruption signal without computing other metrics.
7. FOR ALL valid images, THE Feature_Extractor SHALL produce the same feature vector when given the same image bytes (deterministic output).

---

### Requirement 2: Model Training Pipeline

**User Story:** As a developer, I want a training pipeline that builds a Classifier from synthetic data, so that the system can perform inference without requiring external labeled datasets or APIs.

#### Acceptance Criteria

1. THE Trainer SHALL generate synthetic training data by applying programmatic degradations (blur, brightness reduction, brightness increase, additive noise) at a minimum of three severity levels to a set of clean base images.
2. THE Trainer SHALL assign ground-truth labels (`BLUR`, `UNDEREXPOSURE`, `OVEREXPOSURE`, `NOISE`, `CORRUPTION`, `ACCEPTABLE`) to each synthetically generated sample.
3. WHEN training is initiated, THE Trainer SHALL extract features from all synthetic samples using the Feature_Extractor.
4. WHEN training is complete, THE Trainer SHALL train a RandomForestClassifier on the extracted features and ground-truth labels.
5. WHEN training is complete, THE Trainer SHALL serialize and save the trained Classifier to disk using joblib.
6. IF the saved Classifier file already exists, THEN THE Trainer SHALL overwrite it with the newly trained model.
7. THE Trainer SHALL produce a Classifier file that the Analyzer can load without re-running training.

---

### Requirement 3: Model Inference

**User Story:** As a developer, I want the Analyzer to load the trained Classifier and produce per-issue confidence scores, so that the API can return meaningful quality assessments.

#### Acceptance Criteria

1. WHEN the API starts, THE Analyzer SHALL load the serialized Classifier from disk using joblib.
2. WHEN an image is submitted for analysis, THE Analyzer SHALL extract its feature vector via the Feature_Extractor and pass it to the Classifier.
3. WHEN the Classifier produces output, THE Analyzer SHALL use `predict_proba` to obtain per-class confidence scores for each Defect_Type.
4. WHEN inference is complete, THE Analyzer SHALL compute a Quality_Score as an integer in the range [0, 100] derived from the confidence scores of all detected issues.
5. WHEN inference is complete, THE Analyzer SHALL assign a Quality_Label of `ACCEPTABLE` when Quality_Score is 75 or above, `DEGRADED` when Quality_Score is between 40 and 74 inclusive, and `DEFECTIVE` when Quality_Score is below 40.
6. WHEN inference is complete, THE Analyzer SHALL return a list of Issues, where each Issue contains the Defect_Type, a Severity (`LOW`, `MEDIUM`, or `HIGH`), and a Confidence float.
7. IF the Classifier file is not present at startup, THEN THE API SHALL return HTTP 503 for all `/analyze` requests until the model is loaded.

---

### Requirement 4: Image Upload and Validation

**User Story:** As a developer, I want the API to validate uploaded files before analysis, so that corrupt or non-image inputs are rejected with clear error responses.

#### Acceptance Criteria

1. WHEN a file is uploaded to `POST /analyze`, THE API SHALL verify the file's MIME type is one of: `image/jpeg`, `image/png`, `image/webp`, `image/bmp`, or `image/tiff`.
2. IF the uploaded file has an unsupported MIME type, THEN THE API SHALL return HTTP 415 with a descriptive error message.
3. IF the uploaded file cannot be decoded as an image by OpenCV, THEN THE API SHALL return HTTP 422 with a descriptive error message.
4. IF the uploaded file has a size of zero bytes, THEN THE API SHALL return HTTP 400 with a descriptive error message.
5. THE API SHALL reject uploads larger than 20 megabytes with HTTP 413.

---

### Requirement 5: Analyze Endpoint

**User Story:** As a user, I want to upload an image and receive a structured quality report, so that I can understand what defects are present and how severe they are.

#### Acceptance Criteria

1. WHEN a valid image is submitted to `POST /analyze`, THE API SHALL return HTTP 200 with a JSON body containing `quality_score` (integer), `quality_label` (string), and `issues` (array).
2. WHEN a valid image is submitted to `POST /analyze`, THE API SHALL persist the Analysis_Record to the Database before returning the response.
3. THE API SHALL include `id`, `filename`, and `timestamp` fields in the `POST /analyze` response alongside the quality fields.
4. WHEN the analysis is complete, each element in the `issues` array SHALL contain `type` (string), `severity` (string), and `confidence` (float).
5. IF no defects are detected with confidence above the threshold, THEN THE API SHALL return an empty `issues` array and a Quality_Label of `ACCEPTABLE`.

---

### Requirement 6: History and Retrieval Endpoints

**User Story:** As a user, I want to retrieve past analysis results, so that I can review the quality history of previously uploaded images.

#### Acceptance Criteria

1. WHEN `GET /analyses` is called, THE API SHALL return a paginated JSON list of Analysis_Records ordered by timestamp descending.
2. THE API SHALL accept `page` and `page_size` query parameters for `GET /analyses`, with `page` defaulting to 1 and `page_size` defaulting to 20.
3. THE API SHALL cap `page_size` at 100 to prevent excessive data retrieval.
4. WHEN `GET /analyses/{id}` is called with a valid ID, THE API SHALL return the full Analysis_Record including raw features.
5. IF `GET /analyses/{id}` is called with an ID that does not exist in the Database, THEN THE API SHALL return HTTP 404 with a descriptive error message.
6. THE API SHALL include a `total` count field in the `GET /analyses` response to support frontend pagination.

---

### Requirement 7: Health Check Endpoint

**User Story:** As an operator, I want a health check endpoint, so that I can verify the service is running and the model is loaded before routing traffic to it.

#### Acceptance Criteria

1. WHEN `GET /health` is called, THE API SHALL return HTTP 200 with a JSON body containing a `status` field.
2. WHEN the Classifier is loaded and the Database is reachable, THE API SHALL return `{"status": "ok", "model_loaded": true}` from `GET /health`.
3. WHEN the Classifier is not yet loaded, THE API SHALL return `{"status": "degraded", "model_loaded": false}` with HTTP 200 from `GET /health`.

---

### Requirement 8: Database Persistence

**User Story:** As a developer, I want all analysis results stored in SQLite via SQLAlchemy, so that results are durable and retrievable across API restarts.

#### Acceptance Criteria

1. THE Database SHALL store each Analysis_Record with the fields: `id` (UUID), `filename` (string), `timestamp` (UTC datetime), `quality_score` (integer), `quality_label` (string), `issues` (JSON), and `raw_features` (JSON).
2. WHEN the API starts, THE Database SHALL create all required tables if they do not already exist.
3. WHEN an analysis is persisted, THE Database SHALL commit the record atomically before the API returns the response.
4. IF a database write fails, THEN THE API SHALL return HTTP 500 and not return a partial result to the caller.

---

### Requirement 9: CORS Configuration

**User Story:** As a frontend developer, I want the API to allow cross-origin requests from the frontend origin, so that the React app can communicate with the backend without browser-level CORS errors.

#### Acceptance Criteria

1. THE API SHALL enable CORS for the configured frontend origin via FastAPI middleware.
2. THE API SHALL allow HTTP methods `GET`, `POST`, and `OPTIONS` from the configured origin.
3. WHERE the frontend origin environment variable is not set, THE API SHALL default to allowing `http://localhost:3000`.

---

### Requirement 10: Frontend Upload Page

**User Story:** As a user, I want to upload an image through a web interface, so that I can analyze image quality without using command-line tools.

#### Acceptance Criteria

1. THE Frontend SHALL provide a file picker input that accepts image file types only (`image/*`).
2. THE Frontend SHALL support drag-and-drop file selection in addition to the file picker.
3. WHEN a file is selected, THE Frontend SHALL display a preview of the image before submission.
4. WHEN the "Analyze" button is clicked, THE Frontend SHALL display a loading indicator until the API response is received.
5. IF the API returns an error response, THE Frontend SHALL display a human-readable error message to the user.
6. THE Frontend SHALL read the backend API base URL from the `REACT_APP_API_URL` environment variable.

---

### Requirement 11: Frontend Results View

**User Story:** As a user, I want to see the quality score, label, and detected issues after uploading, so that I can understand the analysis outcome at a glance.

#### Acceptance Criteria

1. WHEN an analysis response is received, THE Frontend SHALL display the Quality_Score as a numeric value between 0 and 100.
2. WHEN an analysis response is received, THE Frontend SHALL display the Quality_Label with color-coding: green for `ACCEPTABLE`, yellow/orange for `DEGRADED`, and red for `DEFECTIVE`.
3. WHEN an analysis response is received, THE Frontend SHALL display each Issue as a row showing the Defect_Type, Severity, and Confidence value.
4. WHEN the issues list is empty, THE Frontend SHALL display a message indicating no defects were detected.

---

### Requirement 12: Frontend History View

**User Story:** As a user, I want to browse past analyses in a history list, so that I can review and compare results over time.

#### Acceptance Criteria

1. THE Frontend SHALL provide a history view that displays a list or table of past Analysis_Records.
2. WHEN the history view is loaded, THE Frontend SHALL fetch the paginated list from `GET /analyses`.
3. WHEN a row in the history list is clicked, THE Frontend SHALL navigate to a detail view showing the full Analysis_Record for that entry.
4. THE Frontend SHALL display the filename, timestamp, Quality_Score, and Quality_Label for each record in the history list.
5. IF the `GET /analyses` request fails, THE Frontend SHALL display an error message rather than an empty list.

---

### Requirement 13: Containerization and Deployment

**User Story:** As an operator, I want the entire system deployable via Docker Compose, so that it can be run in any environment without manual dependency installation.

#### Acceptance Criteria

1. THE System SHALL provide a `Dockerfile` for the backend using `python:3.11-slim` as the base image and `uvicorn` as the application server.
2. THE System SHALL provide a `Dockerfile` for the frontend that builds the React app and serves it via nginx.
3. THE System SHALL provide a `docker-compose.yml` that starts both the backend and frontend services, with the backend on port 8000 and the frontend on port 3000.
4. WHEN `docker compose up` is executed from the project root, THE System SHALL start both services without requiring any manual configuration beyond setting environment variables.
5. THE System SHALL provide a `README.md` with instructions for: setting up the environment, running the model training step, starting the Docker Compose stack, the API endpoint reference, and an explanation of how inference works post-deployment.
6. WHERE the model file does not exist at container startup, THE System SHALL include instructions in the README for running the training step inside the backend container.
