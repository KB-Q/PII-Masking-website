# Documentation

Project documentation lives here.

## API reference

The HTTP API is self-documenting. When the backend is running, FastAPI serves an
interactive OpenAPI spec:

- Swagger UI: `http://<host>:8000/docs`
- ReDoc: `http://<host>:8000/redoc`
- Raw schema: `http://<host>:8000/openapi.json`

> The original internal API specs and Postman collections (which were tied to a private
> internal deployment) have been removed from version control. They remain in the project
> history if needed for reference.
