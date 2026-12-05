# MLOps Lab 6: Serving a Text Classifier on Google Cloud Run

A text topic classifier served as a web API on Google Cloud Run. Send it a sentence and it returns the topic (space, medicine, autos or computer graphics), its confidence, and the probability of each topic.

Live service: **https://topic-api-565542769012.us-east1.run.app**

It is based on GCP_Labs / Cloud_Runner_Labs / Begineer_Lab from the MLOps course (IE7305). The original lab deployed a "Hello, World!" Flask app with no model, pushed the image to Container Registry and deployed it by clicking through the console. This version adds a trained model on a new dataset and rebuilds the deployment around Artifact Registry, reproducible `gcloud` commands, cost limits, revisions with a canary rollout, and structured logging. All changes are listed in [Changes from the original lab](#changes-from-the-original-lab).

![Cloud Run revisions](docs/revisions.png)

---

## Try the live API

    curl https://topic-api-565542769012.us-east1.run.app/health

    curl -X POST https://topic-api-565542769012.us-east1.run.app/predict -H "Content-Type: application/json" -d '{"texts": ["NASA launched a new rocket to study the orbit of Mars", "The doctor prescribed antibiotics for the infection"]}'

The service scales to zero when idle, so the first request after a quiet period can take a few extra seconds while an instance starts.

---

## 1. Requirements

| Tool | Version used | Check with |
|---|---|---|
| Python | 3.13.7 (tested version) | `python3 --version` |
| Docker Desktop | 29.9.2 | `docker --version` |
| Google Cloud CLI (`gcloud`) | 593.0.0 | `gcloud --version` |
| Git | any recent version | `git --version` |

A Google Cloud account with billing enabled is needed to deploy. Tested on macOS (Apple M4).

Python packages (pinned):

| File | Packages | Used for |
|---|---|---|
| `requirements-train.txt` | scikit-learn 1.9.1, joblib 1.6.0, numpy 2.5.5 | Training the model on your computer |
| `requirements-serve.txt` | flask 3.1.3, gunicorn 26.2.0, scikit-learn 1.9.1, joblib 1.6.0, numpy 2.5.5 | The API inside the container (base image `python:3.13-slim`) |

---

## 2. Train the model (optional)

A trained model is already included in `model/`. To train it again:

    git clone https://github.com/DiyaKaswa11/MLOps_Lab6_CloudRun.git
    cd MLOps_Lab6_CloudRun
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements-train.txt
    python train.py

The first run downloads the 20 Newsgroups dataset (about 14 MB). Expected output ends with:

    Test accuracy: 0.8984, test macro F1: 0.8985
    Saved model and metadata to model/

## 3. Run the container on your computer

Make sure Docker Desktop is running. The image is built for `linux/amd64`, the processor type Cloud Run uses; this matters on Apple Silicon Macs, which build ARM images by default.

    docker build --platform linux/amd64 -t topic-api:local .
    docker run -d --rm --platform linux/amd64 -p 8080:8080 --name topic-api topic-api:local
    curl http://localhost:8080/health

Expected:

    {"model_version":"20261205031612","revision":"local","status":"healthy"}

Stop it with `docker stop topic-api`.

## 4. Deploy to Cloud Run

Set your own values first:

    PROJECT_ID=your-project-id
    REGION=us-east1
    IMAGE=$REGION-docker.pkg.dev/$PROJECT_ID/mlops-lab6/topic-api:v1

One-time setup (log in, choose the project, enable the services, create an Artifact Registry repository):

    gcloud auth login
    gcloud config set project $PROJECT_ID
    gcloud config set run/region $REGION
    gcloud services enable run.googleapis.com artifactregistry.googleapis.com
    gcloud artifacts repositories create mlops-lab6 --repository-format=docker --location=$REGION
    gcloud auth configure-docker $REGION-docker.pkg.dev

If creating the repository fails with `PERMISSION_DENIED` right after enabling the services, wait a minute or two and run it again; newly enabled services take a short time to become available.

Build, push and deploy:

    docker build --platform linux/amd64 -t $IMAGE .
    docker push $IMAGE
    gcloud run deploy topic-api --image $IMAGE --region $REGION --port 8080 --allow-unauthenticated --memory 512Mi --cpu 1 --concurrency 8 --min-instances 0 --max-instances 2 --timeout 30 --set-env-vars CONFIDENCE_THRESHOLD=0.0 --labels lab=mlops-lab6

The deploy ends with a line like:

    Service URL: https://topic-api-<number>.us-east1.run.app

| Setting | Value | Why |
|---|---|---|
| `--min-instances` | 0 | Scales to zero when idle, so an unused service costs nothing |
| `--max-instances` | 2 | Caps cost if traffic spikes |
| `--concurrency` | 8 | Requests per instance, matching gunicorn's 8 threads |
| `--memory`, `--cpu` | 512Mi, 1 | Enough for the 3 MB model |
| `--timeout` | 30 | Ends requests that take longer than 30 seconds |
| `CONFIDENCE_THRESHOLD` | 0.0 | Below this confidence the API answers "uncertain" |

## 5. Canary rollout of a new revision

Every deploy creates a new **revision**. This sequence releases a change safely. The change here is `CONFIDENCE_THRESHOLD=0.7`, set through an environment variable without rebuilding the image.

    # Deploy v2 with no traffic and its own test URL (tag "candidate")
    gcloud run deploy topic-api --image $IMAGE --region $REGION --no-traffic --tag candidate --update-env-vars CONFIDENCE_THRESHOLD=0.7

    # Send half of the traffic to v2
    gcloud run services update-traffic topic-api --region $REGION --to-tags candidate=50

    # Promote v2 to all traffic
    gcloud run services update-traffic topic-api --region $REGION --to-latest

    # Roll back instantly if needed (use the revision name shown by Cloud Run)
    gcloud run services update-traffic topic-api --region $REGION --to-revisions topic-api-00001-x8x=100

What happened when this was run:

| Step | Result |
|---|---|
| Deploy v2 with no traffic | `topic-api-00002-kek` created, serving 0% |
| Same sentence ("The telescope captured images of a distant galaxy") | v1: `"topic": "space"` (confidence 0.6634). v2 through its candidate URL: `"topic": "uncertain"`, because 0.6634 is below 0.7 |
| 50/50 split | 8 health checks were answered by both revisions (Cloud Run routes each request randomly by percentage) |
| Promote | v2 served 100% |
| Roll back, then promote again | Traffic moved to v1 instantly, then back to v2 |

The service currently runs revision `topic-api-00002-kek` (confidence threshold 0.7).

## 6. Logs and metrics

The app writes one JSON log line per request. Cloud Logging reads the `severity` and `message` fields automatically, and the other fields can be queried:

    gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="topic-api" AND jsonPayload.message="Prediction served"' --freshness 1h --limit 5 --format 'table(timestamp, jsonPayload.revision, jsonPayload.topics, jsonPayload.latency_ms)'

Output from the test runs:

    TIMESTAMP                    REVISION             TOPICS         LATENCY_MS
    2026-12-05T03:26:14.409565Z  topic-api-00001-x8x  ['space']      3.1
    2026-12-05T03:26:12.043707Z  topic-api-00002-kek  ['uncertain']  23.7
    2026-12-05T03:25:04.129759Z  topic-api-00001-x8x  ['space']      30.7

The same sentence gets a different answer on each revision, and each log line records which revision answered.

![Cloud Run metrics](docs/metrics.png)

The metrics show the test requests (all 2xx), their latencies, and the container instance count going from active to idle afterwards. Billable instance time is only counted while requests are being served.

## 7. Clean up

To stop all charges when the lab is no longer needed:

    gcloud run services delete topic-api --region $REGION
    gcloud artifacts repositories delete mlops-lab6 --location $REGION

---

## API

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service description, topics and endpoints |
| GET | `/health` | Status, serving revision and model version |
| GET | `/model-info` | Dataset, model, metrics, confidence threshold and revision |
| POST | `/predict` | `{"text": "..."}` or `{"texts": ["...", "..."]}` (1 to 50 texts, each up to 5,000 characters) |

Each prediction contains `topic`, `best_guess`, `confidence` and the probability of each topic. Invalid input returns status 400 with a message, for example `{"error": "Each text must be a non-empty string"}`.

## Results

20 Newsgroups, 4 categories (2,365 training posts, 1,575 test posts):

| Topic | Precision | Recall | F1 |
|---|---|---|---|
| autos | 0.8348 | 0.9444 | 0.8863 |
| computer_graphics | 0.9123 | 0.9357 | 0.9239 |
| medicine | 0.9397 | 0.8662 | 0.9014 |
| space | 0.9201 | 0.8477 | 0.8824 |

Test accuracy 0.8984 and macro F1 0.8985. The smoothing parameter (alpha = 0.1) was chosen by 5-fold cross-validation on the training set (macro F1 0.9062).

---

## Changes from the original lab

### Dataset
- The original had no dataset. This version uses **20 Newsgroups** from scikit-learn: forum posts from 4 categories (sci.space, sci.med, rec.autos, comp.graphics).
- Email headers, signatures and quoted replies are removed, so the model learns from the text of each post rather than from names or email addresses.

### Model
- The original had no model ("Hello, World!"). This version trains a **TF-IDF + Complement Naive Bayes** text classifier (`train.py`), tunes it with cross-validation, and evaluates it on the separate test set.
- The trained model and its metadata (metrics, version, training date) are packaged into the image and returned by `/model-info`.

### Cloud Run (the main part of this lab)
- **Artifact Registry instead of Container Registry.** The original pushed to `gcr.io`, which Google has shut down. Images now go to an Artifact Registry repository (`us-east1-docker.pkg.dev/...`).
- **Built for Cloud Run's processor type.** Images are built with `--platform linux/amd64`. Built on an Apple Silicon Mac without it, the image would be ARM and would not run on Cloud Run.
- **Reads `$PORT` and uses a production server.** The original hard-coded port 8080 in Flask's development server. The container now starts gunicorn on the port Cloud Run provides, as a non-root user, with Python 3.13 instead of 3.8 (end of life) and pinned packages.
- **Deployed with `gcloud` commands** instead of console clicks, so the deployment is reproducible and documented.
- **Cost and scaling limits:** scale to zero, at most 2 instances, set CPU, memory, concurrency and timeout.
- **Configuration through environment variables:** `CONFIDENCE_THRESHOLD` changes behaviour without rebuilding the image.
- **Revisions, canary rollout and rollback:** a new revision deployed with no traffic, tested on its own tagged URL, given 50% of traffic, promoted, rolled back and promoted again.
- **Structured logging:** JSON log lines with the revision, topics and latency, queried with `gcloud logging read`.
- **The API reports which revision answered** (`K_REVISION`), which makes traffic splits visible.
- Added `.dockerignore`, input validation (status 400 for bad input) and a cleanup section.

---

## Project structure

    MLOps_Lab6_CloudRun/
    ├── app.py                   # Flask API served by gunicorn
    ├── train.py                 # Trains and evaluates the classifier
    ├── model/
    │   ├── model.joblib         # Trained model (3 MB)
    │   └── metadata.json        # Dataset, metrics and version
    ├── Dockerfile
    ├── .dockerignore
    ├── requirements-train.txt
    ├── requirements-serve.txt
    ├── docs/                    # Screenshots used in this README
    └── README.md

## Troubleshooting

- **`failed to connect to the docker API`**: Docker Desktop is not running. Open it and wait for "Engine running".
- **`CERTIFICATE_VERIFY_FAILED` when training on a Mac**: Python from python.org needs its certificates installed once: `open "/Applications/Python 3.13/Install Certificates.command"`.
- **The deployed service fails to start with an "exec format error"**: the image was built for ARM. Rebuild with `--platform linux/amd64` and push again.
- **`PERMISSION_DENIED` when creating the repository**: wait a minute after enabling the services, then retry.
- **`curl` takes a few seconds the first time**: the service scales to zero when idle and is starting an instance (a cold start).
