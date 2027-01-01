# Testing and local container deployment

Extract these files into the existing breast-cancer-ml-project root.
Keep the trained model and metadata produced by src/train.py.

1. In the project's existing virtual environment, install the test HTTP client:
   `python -m pip install httpx`
2. Run tests: `python -m unittest discover -s tests -v`
3. Generate runtime dependencies: `python prepare_deployment.py`
4. In PowerShell, detect the Python major/minor version:
   `$pyver = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"`
5. Build: `docker build --build-arg "PYTHON_VERSION=$pyver" -t breast-cancer-api .`
6. Stop any local Uvicorn process on port 8000 first.
7. Generate a temporary local demonstration key:
   `$env:API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"`
8. Run: `docker run --rm --name breast-cancer-api -p 127.0.0.1:8000:8000 -e API_KEY breast-cancer-api`
9. Open http://127.0.0.1:8000/docs and use the Swagger Authorize dialog with
   the secret key from your local PowerShell environment.
10. Stop the container with Ctrl+C or `docker stop breast-cancer-api`.

The Dockerfile defaults to requiring an API key. Do not put keys inside
source code, the Dockerfile, Git or the image. Use the cloud provider's
secret configuration at deployment. Docker Desktop must be installed
and running. This is an educational API; do not submit real patient data.

The automated tests were exercised using a separately trained educational
fixture model. The Docker image itself has not been built in the assistant
environment. Run the above steps with your own trusted model artifact.
