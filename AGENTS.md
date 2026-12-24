# Workspace Rules: brewview-agent

- This service never connects to the Brewview core database. Business data comes only from Brewview Core's REST API.
- Chat endpoints require login. Never add an unauthenticated route that reaches the model or a tool.
- Tools never write to Core. Actions the user may take (book, cancel) are returned as `actions` cards by `propose_*` tools; the client performs them on Core with the user's token after the user confirms. Every tool validates its own arguments (ids are UUIDs before they go into a URL), calls Core, and returns a projection without reviewer identity, owner ids, QR tokens, booking codes or other personal data. The user's location is used by tools and never placed in model messages.
- One narrow exception to "never write": `POST /v1/admin/moderation/score` stores an advisory risk score through `PUT /api/admin/moderation/cases/{id}/risk`, with the admin's own token, after validating the score in code. Do not add other writes; anything else is an action card.
- Copilot/admin tasks (`app/tasks`) fetch their data themselves, send it once as `untrusted_data`, and validate the model's JSON in code (ids must exist, numbers in range) before returning it.
- Tool output goes to the model inside `untrusted_data`. Do not weaken the system prompt rules about it.
- Do not send personal data (email, phone, passwords) to the LLM provider.
- Tests use the fake Core (`httpx.MockTransport`), the fake model and a disposable SQLite file. Never call a real LLM or the configured database from tests.
- Schema changes go through new Alembic revisions; never edit an applied revision.
- Ask before adding dependencies.
