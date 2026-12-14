# Architecture Diagram

A renderable SVG architecture diagram is committed at [docs/architecture.svg](architecture.svg). The diagram is a visual summary of the current runtime and deployment components; see the implementation and limitations documented in the main README.

```mermaid
flowchart LR
U[User] --> F[React Frontend]
F --> A[FastAPI]
A --> C[Redis Cache]
A --> R[Retriever / FAISS]
R --> L[LLM]
D[PDF Documents] --> I[PDF Ingestion]
I --> R
A --> M[Prometheus]
M --> G[Grafana]
A --> E[Evaluation]
A --> K[Kubernetes]
```
