# Requirements Document

## Introduction

This document defines requirements for an AI-powered image quality and defect detection application. The system accepts uploaded images, extracts engineered features (blur, exposure, noise, corruption), classifies image quality using a trained RandomForestClassifier, persists results to a SQLite database, and exposes a REST API consumed by a React single-page frontend. All inference is performed locally using classical computer vision techniques — no deep learning frameworks and no external AI APIs are used.

The system is packaged as two Docker containers (backend and frontend) orchestrated by Docker Compose.

---

## Glossary

- **Analyzer**: The backend Python FastAPI service that receives image uploads and returns quality analysis results.
- **Feature_Extractor**: The `feature_extraction.py` module responsible for computing engineered image features from a decoded image array.
- **Classifier**: The trained `RandomForestClassifier` (scikit-learn) loaded from `model.pkl` that maps feature vectors to quality labels.
- **Trainer**: The standalone `train_model.py` script that generates synthetic training data and trains the Classifier.
- **Image_Store**: The SQLite database managed by SQLAlchemy that persists analysis results.
- **API**: The FastAPI application exposing the defined HTTP endpoints.
- **Frontend**: The React single-page application served on port 3000.
- **Quality_Label**: One of three discrete class strings — `ACCEPTABLE`, `DEGRADED`, or `DEFECTIVE`.
- **Quality_Score**: An integer in the range [0, 100] representing overall image quality.
- **Issue**: A detected defect with a `type` string, a `severity` string, and a `confidence` float in [0.0, 1.0].
- **Severity_Level**: One of `LOW`, `MEDIUM`, or `HIGH`.
- **Blur_Score**: The Laplacian variance of the image, computed by the Feature_Extractor.
- **Exposure_Score**: The mean brightness derived from the V channel of the HSV representation of the image.
- **Noise_Score**: The high-frequency energy ratio derived from the image's frequency domain representation.
- **Entropy_Score**: Shannon entropy of the image's pixel value distribution used for corruption detection.

---

## Requirements

### Requirement 1: Image Upload and Analysis

**User Story:** As a quality control operator, I want to upload an image and receive a structured quality report, so that I can quickly determine whether an image meets acceptable quality standards.

#### Acceptance Criteria

1. WHEN a valid image file (JPEG, PNG, BMP, or TIFF) is submitted via `POST /analyze`, THE Analyzer SHALL return a JSON response containing `quality_score` (integer), `quality_label` (string), and `issues` (array).
2. WHEN the submitted file cannot be decoded as a valid image, THEN THE Analyzer SHALL return HTTP 422 with a descriptive error message.
3. WHEN the submitted request contains no file part, THEN THE Analyzer SHALL return HTTP 422 with a descriptive error message.
4. WHEN an image is successfully analyzed, THE Analyzer SHALL persist the result to the Image_Store before returning the response.
5. THE Analyzer SHALL complete the analysis and return a response within 5 seconds for images up to 10 MB.
6. WHEN the image file size exceeds 20 MB, THEN THE Analyzer SHALL return HTTP 413 with a descriptive error message.

---

### Requirement 2: Feature Extraction

**User Story:** As a system architect, I want image quality features extracted from engineered signal-processing metrics, so that the system performs inference without relying on external AI services or deep learning frameworks.

#### Acceptance Criteria

1. THE Feature_Extractor SHALL compute the Blur_Score as the variance of the Laplacian of the grayscale image.
2. THE Feature_Extractor SHALL compute the Exposure_Score as the mean pixel value of the V (value) channel of the HSV color representation of the image.
3. THE Feature_Extractor SHALL compute the Noise_Score as the ratio of high-frequency energy to total energy using the two-dimensional discrete Fourier transform of the grayscale image.
4. THE Feature_Extractor SHALL compute the Entropy_Score as the Shannon entropy of the normalized pixel value histogram of the grayscale image.
5. WHEN the decoded image array has zero pixels or cannot produce finite feature values, THEN THE Feature_Extractor SHALL raise a ValueError with a descriptive message.
6. THE Feature_Extractor SHALL expose all four features as a single fixed-length numeric vector suitable for direct input to the Classifier.
7. THE Feature_Extractor SHALL be implemented entirely within a single module named `feature_extraction.py`.

---

### Requirement 3: Classification and Scoring

**User Story:** As a quality control operator, I want the system to categorize images into clear quality tiers with a numeric score, so that I can triage large batches of images efficiently.

#### Acceptance Criteria

1. THE Classifier SHALL assign every analyzed image exactly one Quality_Label from the set `{ACCEPTABLE, DEGRADED, DEFECTIVE}`.
2. THE Classifier SHALL derive the Quality_Score as an integer in the range [0, 100], where higher values indicate better quality.
3. WHEN the Quality_Label is `ACCEPTABLE`, THE Classifier SHALL produce a Quality_Score in the range [70, 100].
4. WHEN the Quality_Label is `DEGRADED`, THE Classifier SHALL produce a Quality_Score in the range [30, 69].
5. WHEN the Quality_Label is `DEFECTIVE`, THE Classifier SHALL produce a Quality_Score in the range [0, 29].
6. THE Classifier SHALL be a `RandomForestClassifier` from the scikit-learn library, serialized to `model.pkl` using joblib.
7. THE Classifier SHALL NOT use deep learning frameworks or external AI APIs for inference.

---

### Requirement 4: Issue Detection and Reporting

**User Story:** As a quality control operator, I want to see which specific defects were found and their severity, so that I can understand why an image was flagged.

#### Acceptance Criteria

1. THE Feature_Extractor SHALL evaluate each image for four distinct issue types: `blur`, `underexposure`, `overexposure`, `noise`, and `corruption`.
2. WHEN an issue is detected, THE Analyzer SHALL include it in the `issues` array with fields `type` (string), `severity` (Severity_Level string), and `confidence` (float in [0.0, 1.0]).
3. WHEN no issues are detected, THE Analyzer SHALL return an empty `issues` array.
4. THE Analyzer SHALL assign Severity_Level `LOW` when the feature metric deviates from the acceptable range by less than one standard deviation as established during training.
5. THE Analyzer SHALL assign Severity_Level `MEDIUM` when the feature metric deviates from the acceptable range by one to two standard deviations.
6. THE Analyzer SHALL assign Severity_Level `HIGH` when the feature metric deviates from the acceptable range by more than two standard deviations.
7. WHEN an image fails to decode, THE Analyzer SHALL include a `corruption` issue with Severity_Level `HIGH` and confidence 1.0 in the `issues` array.

---

### Requirement 5: Model Training with Synthetic Data

**User Story:** As a developer, I want a standalone training script that generates labeled synthetic training data and trains the Classifier, so that the system can be bootstrapped without requiring a real labeled image dataset.

#### Acceptance Criteria

1. THE Trainer SHALL generate synthetic clean base images using PIL and numpy, including solid color images, gradient images, and simple geometric shape images.
2. THE Trainer SHALL apply blur degradations at a minimum of three severity levels to clean base images to produce labeled training examples.
3. THE Trainer SHALL apply brightness degradations (underexposure and overexposure) at a minimum of three severity levels to produce labeled training examples.
4. THE Trainer SHALL apply noise degradations at a minimum of three severity levels to produce labeled training examples.
5. THE Trainer SHALL assign the label `ACCEPTABLE` to clean base images and mildly degraded images.
6. THE Trainer SHALL assign the label `DEGRADED` to moderately degraded images.
7. THE Trainer SHALL assign the label `DEFECTIVE` to severely degraded images.
8. THE Trainer SHALL use the Feature_Extractor to compute feature vectors for all generated training images.
9. THE Trainer SHALL train a `RandomForestClassifier` on the generated feature vectors and labels.
10. THE Trainer SHALL serialize the trained Classifier to `model.pkl` using joblib.
11. WHEN executed as a standalone script (`python train_model.py`), THE Trainer SHALL complete training and save `model.pkl` without requiring any command-line arguments.

---

### Requirement 6: REST API Contract

**User Story:** As a frontend developer, I want a clearly defined REST API with predictable response shapes, so that I can build the frontend independently of backend implementation details.

#### Acceptance Criteria

1. THE API SHALL expose `POST /analyze` accepting a multipart form-data request with a file field named `file` and returning the response shape `{"quality_score": int, "quality_label": str, "issues": [{"type": str, "severity": str, "confidence": float}]}`.
2. THE API SHALL expose `GET /analyses` returning a paginated list of past analysis results, accepting optional `page` (integer, default 1) and `page_size` (integer, default 20) query parameters.
3. THE API SHALL expose `GET /analyses/{id}` returning the single analysis result for the given identifier, or HTTP 404 if the identifier does not exist.
4. THE API SHALL expose `GET /health` returning `{"status": "ok"}` with HTTP 200 when the service is running normally.
5. THE API SHALL return all responses with `Content-Type: application/json`.
6. THE API SHALL include CORS headers permitting requests from any origin to support frontend development and Docker Compose deployments.
7. WHEN `GET /analyses` is called with a `page` value less than 1, THEN THE API SHALL return HTTP 422 with a descriptive error message.
8. WHEN `GET /analyses` is called with a `page_size` value less than 1 or greater than 100, THEN THE API SHALL return HTTP 422 with a descriptive error message.

---

### Requirement 7: Persistence and History

**User Story:** As a quality control operator, I want to retrieve past analysis results, so that I can audit image quality trends over time.

#### Acceptance Criteria

1. THE Image_Store SHALL persist each analysis result with the following fields: unique integer identifier, original filename, Quality_Score, Quality_Label, issues (JSON-serialized), and timestamp of analysis.
2. WHEN `GET /analyses` is called, THE API SHALL return results ordered by timestamp descending (most recent first).
3. THE Image_Store SHALL use SQLite as the database engine, managed through SQLAlchemy ORM models.
4. WHEN the backend service starts and the database file does not exist, THE Analyzer SHALL create the database schema automatically before accepting requests.
5. THE Image_Store SHALL retain analysis results across backend service restarts without data loss.

---

### Requirement 8: Frontend — Upload and Analysis UI

**User Story:** As a quality control operator, I want a browser-based interface to upload images and view analysis results, so that I can use the system without command-line tools.

#### Acceptance Criteria

1. THE Frontend SHALL display a file upload area that accepts drag-and-drop of image files as well as click-to-browse file selection.
2. WHEN a valid image file is selected, THE Frontend SHALL display a preview of the image before analysis is initiated.
3. WHEN the user clicks the "Analyze" button, THE Frontend SHALL send the selected image to `POST /analyze` and display a loading indicator until the response is received.
4. WHEN the analysis response is received, THE Frontend SHALL display the Quality_Score, Quality_Label, and each detected Issue with its type, severity, and confidence.
5. WHEN the API returns an error response, THE Frontend SHALL display a human-readable error message and allow the user to retry.
6. THE Frontend SHALL be implemented using React with plain CSS and no third-party UI component libraries.
7. THE Frontend SHALL be served on port 3000.

---

### Requirement 9: Frontend — History List

**User Story:** As a quality control operator, I want to see a list of previously analyzed images, so that I can review past results without re-uploading images.

#### Acceptance Criteria

1. THE Frontend SHALL fetch and display the history list from `GET /analyses` on initial page load and after each new analysis.
2. THE Frontend SHALL display each history entry with filename, Quality_Label, Quality_Score, and analysis timestamp.
3. WHEN a history entry is clicked, THE Frontend SHALL fetch the full result from `GET /analyses/{id}` and display the detailed issues list.
4. WHEN the history list is empty, THE Frontend SHALL display a message indicating no analyses have been performed yet.
5. WHEN the history fetch fails, THE Frontend SHALL display an error message and provide a retry option.

---

### Requirement 10: Deployment with Docker Compose

**User Story:** As a DevOps engineer, I want the entire application deployable with a single `docker compose up` command, so that onboarding a new environment requires minimal manual steps.

#### Acceptance Criteria

1. THE Analyzer SHALL be packaged in a Dockerfile that installs all Python dependencies and runs the FastAPI application with Uvicorn on port 8000.
2. THE Frontend SHALL be packaged in a Dockerfile that builds the React application and serves the production build on port 3000.
3. THE deployment configuration SHALL include a `docker-compose.yml` that defines both services, maps host ports 8000 and 3000, and wires the frontend's API base URL to the backend service.
4. WHEN `docker compose up --build` is executed from the repository root, THEN both services SHALL start successfully and the health endpoint SHALL respond with HTTP 200 within 30 seconds.
5. THE repository SHALL include a `README.md` with steps covering prerequisites, how to train the model, how to build and start the containers, and how to access the frontend.
6. WHEN the backend container starts, THE Analyzer SHALL verify that `model.pkl` exists and load it before accepting requests, returning HTTP 503 if the model file is absent.
