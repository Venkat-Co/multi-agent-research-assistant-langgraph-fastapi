# EC2 Deployment

1. Copy the project to the EC2 host at `/opt/multi-agent-research-assistant`.
2. Install Docker Engine and the Docker Compose plugin.
3. Create `/opt/multi-agent-research-assistant/.env`.
4. Run `docker compose up -d --build`.
5. Copy `deploy/systemd/research-assistant.service` to `/etc/systemd/system/`.
6. Run `sudo systemctl daemon-reload`.
7. Run `sudo systemctl enable research-assistant`.
8. Run `sudo systemctl start research-assistant`.

Docker handles container restarts with `restart: unless-stopped`, and systemd ensures the stack comes up on host reboot.
