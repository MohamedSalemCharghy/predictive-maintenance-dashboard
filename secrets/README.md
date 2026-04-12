Create these files before starting the production compose stack:

- `app_admin_password.txt`
  Contains the bootstrap admin password used only when no users exist yet.
- `database_url.txt`
  Example: `postgresql+psycopg://industrial:replace-me@postgres:5432/app_db`
- `postgres_password.txt`
  Contains the PostgreSQL password for the `postgres` service.

These files are ignored by Git and mounted into `/run/secrets` inside the containers.
