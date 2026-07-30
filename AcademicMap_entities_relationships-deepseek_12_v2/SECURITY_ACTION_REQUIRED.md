# Security action required

1. The public repository history may contain a previously committed credential. Treat that credential as compromised.
2. Revoke and rotate affected credentials at their issuing platforms. Removing a value from the latest tree does not revoke it or erase Git history.
3. V2 no longer reads credentials from repository files. LLM, embedding, and administration credentials are read from environment variables only.
4. This task does not rewrite public history and never uses a force push.
5. If historical removal is required, prepare a separate controlled migration with owner approval, backup, collaborator coordination, credential rotation, and post-migration verification.

Run the V2 scanner before every commit:

```bash
python tools/secret_scan.py
```
