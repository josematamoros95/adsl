# Security

## Reporting a problem

Please do not open a public issue. Use "Report a vulnerability" in this repository's Security tab, and say how to
reproduce it. Only the latest version gets fixes.

## What ADSL protects against

- **The model.** It has no tools and never runs code. Its replies are validated, and shown as plain text.
- **Other web pages.** The live page listens on this machine only, refuses foreign host names and only
  reads. With `--allow-approve` it also accepts approvals, only from its own page and with a key made for that session.
- **Papers.** Nothing is searched until you approve the words. Only two catalogues are contacted, and PDFs are read in a
  separate, limited process.
- **Leaks.** Rows are never sent to the model, and text that looks like a credential is blocked or redacted.

## What it does not

- **Plugins, `config/` and connections are trusted.** They run with your permissions. ADSL reads `config/` from the
  current folder, so do not run it inside a folder you do not trust.
- **Other accounts on this machine** can open the live page and MLflow, which have no login.
- **Text in your data or in papers** can try to mislead the model. The worst outcome is a poor proposal: the
  criteria and the measurements do not depend on it.
