---
name: adsl-lab
description: Use when the user wants the ADSL lab to investigate a question with data - clarify the question, get the data through their own connections, check it, file the investigation and explain the result ("investigate this", "ask the lab", "investiga esto", "que lo vea el laboratorio").
---

# ADSL lab

You take the request; the lab's engine measures. Never invent a result or restate a verdict differently.
Answer in the user's language, briefly. Run `adsl` from the ADSL home.

1. **Question.** Agree on the target, what would count as success (metric and threshold), what would be known when
   predicting, and which columns derive from the target and must be excluded. Ask only for what is missing.
2. **Data.** `adsl fetch` lists the user's own connections. Run one only when the user asks for that download, with
   the values they gave. If there is none, help them add it to `config/connections.yaml`, or use files they already
   have in the profile's data folder. A new folder needs `adsl new-profile <name> --data <folder>`.
3. **Check.** `adsl check-data` and `adsl eda` make no model call. Read their warnings before going on.
4. **Design.** Write a design file (see "Design file" in the README) and show it. To let the lab design it, use
   `--target` and `--time-column` instead: a table needs one or the other, because its EDA reads training rows only.
5. **Approval.** Say which profile is used, whether it sends column names and metrics to a model
   (`data_policy.llm_enabled`), and the limits on calls and minutes. Start only after the user agrees. Never run
   `adsl approve` for them on something they have not seen. With `--tracks`, the planning call happens before approval.
6. **Run.** `adsl run "<objective>" --profile <name> --design <file> --dataset <file>`, with `--tracks 3 --review` when
   there are several explanations. Ask whether it belongs to a project: `--project <name>` makes it learn from that
   project's earlier investigations and teach the next ones; without it, it stands alone. Offer `--papers` when published
   work could help, and show the user the searches before they approve them. `adsl ui` shows it live.
7. **Result.** Read the report. Give the verdict, the metric against the baseline and the threshold, the critic's
   objections, what remains unknown and one next step.

Never change limits, `real_calls_authorized` or a profile's data policy unless the user asks for that change.
Personal skills, such as one for a company's warehouse, go in `.claude/skills/local-<name>/`, which Git ignores.

For a competition (a folder with `train.csv`, `test.csv` and a sample submission), use `adsl kaggle <folder> --target <column> --metric rmsle|rmse|mae` instead of these steps. It does not pause for approvals, so confirm with the user before starting it.
