# inbox

Drop raw data here, one folder per use case, then run `aief ingest`:

```
inbox/
  my-faq/
    faq.xlsx            # csv, tsv, jsonl, json, xlsx: a table with one row per case
    handbook.md         # txt, md: documents a model drafts questions from (needs --endpoint)
    ingest.yaml         # optional: task, columns, endpoint, target_lang
```

`aief ingest` writes `usecases/my-faq/cases.draft.jsonl` and `ingest_report.md`. Drafts are not the golden
dataset: a person reads them, fixes them, and runs `aief approve usecases/my-faq --all --reviewer NAME`.

**Everything in this folder is committed with the repository.** If the repository is public, so is the data.
Put only data you are allowed to publish here, or work in a private copy. With `--endpoint`, the raw text is
also sent to that model endpoint.

Optional `ingest.yaml`:

```yaml
task: qa.closed                 # override the task inferred from the columns
columns: {input: 客戶提問, answer: 標準回覆}   # when headers are not recognised
endpoint: claude-haiku          # model that drafts cases from documents
target_lang: zh-TW              # translation tasks
```

See "From raw data to a golden dataset" in the main README for the recognised column names.
