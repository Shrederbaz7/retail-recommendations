# Contributing Guidelines

Thank you for your interest in the Retail Recommendation System project! This guide will help you understand the process of making changes.

## The process of making changes

1. **Fork Repository**: Create a copy of this repository in your GitHub account.
2. **Create a branch**: Create a new branch for your feature or fix (`git checkout -b feature/your-feature-name`).
3. **Making changes**: Make the necessary changes to the code.
4. **Quality check**: Make sure the code passes all checks:
   - `make lint` (style check using ruff and black)
   - `mypy src/` (type check)
   - `make test` (run tests with coverage check)
5. **Commit**: Make a commit with a clear message that follows the Conventional Commits standard (for example, `feat: add new recommendation algorithm`).
6. **Pull request**: Submit a merge request (Pull Request) to the main branch `main` of the source repository.

## Code Standards

- The code must be formatted using `black`.
- The `ruff` linter must not produce any errors.
- All new features must be covered by unit tests (`pytest`).
- Type annotations are mandatory for all new functions and methods.

## Questions?

If you have any questions, feel free to open an Issue (task) in the repository before starting work on large‑scale changes.
