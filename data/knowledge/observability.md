Every helper emits a step trace with helper name, duration, token estimate, estimated cost, input preview, and output preview.
JSONL traces are written to logs/traces.jsonl.
If Langfuse credentials are present, the app can mirror traces to Langfuse with nested observations.
Cache hits are logged as a dedicated cache step.
Tracing exists to make route decisions, latency spikes, and weak evidence easy to debug.
