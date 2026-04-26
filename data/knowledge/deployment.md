The API runs with FastAPI and Uvicorn inside Docker on port 8000.
docker-compose.yml sets restart: unless-stopped so the service comes back after crashes or reboots.
The EC2 systemd unit launches docker compose at boot.
GitHub Actions runs unit tests and the evaluation gate on pull requests and pushes to main.
The deployment target is a single EC2 host with Docker installed and port 8000 exposed.
