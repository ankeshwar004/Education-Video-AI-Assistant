# Coding and testing instructions

## Code

- Look for an existing function, class, or data type before adding one. Reuse or extend it when it fits.
- Keep the design simple. Use functions for stateless transformations and classes for components that own state, resources, or orchestration.
- Pass dependencies directly when that makes code easier to use or test. Add an abstraction only when it simplifies a concrete use case.
- Keep changes focused on the task and preserve behavior that existing callers rely on.

## Tests

- Prefer fast, local checks. Skip slow tests and tests that make real API calls, download models, or run full ML inference.
- Reuse existing tests, fixtures, and production entry points where possible. Add a small unit test when it covers a specific regression.
- Keep tests easy to read. Use fixed inputs and small fakes at external boundaries. Exercise the production function directly.
- Record the checks that ran and any relevant checks that were skipped in [progress.md](progress.md).
