# Review findings (in progress)

Baseline: commit `b9c3aa6`, Python 3.11 on Windows. Baseline test suite: 71 passed, branch coverage 80.66%. These are local results, not production measurements.

| Component | Evidence and finding | Action | Remaining verification |
| --- | --- | --- | --- |
| Semantic cache | Similarity and extracted legal fields do not establish that two questions have the same legal answer. Partitions were bounded individually but their number was unbounded. Redis hits were reinserted locally using the new query vector, allowing similarity drift. | Disabled by default; bound local partition count; do not backfill a Redis hit with a different vector. | Redis partition count remains unbounded until TTL expiry. Corpus-wide false-hit evaluation, version invalidation and hard-negative coverage are still required before enabling. |
| Pagination | `CursorCodec` uses URL-safe base64 JSON, not HMAC. Repositories apply ownership filters separately. | Corrected README and class description. | Cursors remain editable; assess whether signed cursors are required for the deployment. |
| Corpus | Dockerfile copies the three corpus files and runs `dataops-audit`; readiness checks graph availability. | Retained existing implementation. | Docker build and deployed artifact checks not run. |
| Cloud Run Redis | Terraform specifies Direct VPC Egress when Redis is enabled. | Retained existing implementation. | Terraform validation and live connectivity not run. |
| Streaming | The unified implementation uses streaming events; the distributed `HttpLegalAgentAdapter` wraps a completed answer in a one-element iterator. | Documented as an open issue. | End-to-end real-provider streaming and cancellation need validation in both topologies. |
| Architecture checks | Existing AST tests use formal line-count and docstring restrictions and do not fully resolve relative imports or cycles. | Documented as an open issue. | Replace with behavior-focused dependency contracts and regression cases. |

No production latency, accuracy, GPU or cloud performance claims follow from these checks.
