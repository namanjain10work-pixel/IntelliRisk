# IntelliRisk local dashboard

Keep this folder at the repository root. Run from the Ubuntu WSL terminal with Docker Desktop running and the verified PaySim model present. Start the existing PostgreSQL service for the first import.

    python3 docker/start.py

Open http://127.0.0.1:8080/ or /docs. The script checks the frozen v1 summary. The first build needs internet access. The first import asks for the local intellirisk_user password if needed. Docker gets separate random credentials in ignored files under docker/. Keep those files private and retain them across restarts.

The app uses a read-only role and a read-only bind mount of the local model. Keep the model readable by the container. The database volume is a point-in-time copy. WSL changes do not automatically sync. No training pipeline runs in the containers. The original empty root docker-compose.yml is unused.

    docker compose -f docker/compose.yaml ps
    docker compose -f docker/compose.yaml logs --tail 40 app
    docker compose -f docker/compose.yaml stop
    docker compose -f docker/compose.yaml up -d --wait

Use the explicit -f path. Rerun start.py after source changes to rebuild the app. The script skips importing into a nonempty database. Do not remove the volume to troubleshoot. No web login is configured. Keep the demo bound to localhost.
