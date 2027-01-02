<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-dark.svg">
  <img src="docs/brand/logo-light.svg" alt="ADSL, Autonomous Data Science Lab" height="144">
</picture>

# ADSL: Autonomous Data Science Lab

A small data science lab that runs on your own Windows machine. You ask a question about your data; a team of AI
agents proposes experiments and reviews the evidence, while a deterministic engine runs and measures them. You
approve the plan and get a one-page report with a verdict you can audit.

![The lab's live page: a kanban board above an office where the researchers record their experiments in the MLflow corner](docs/images/laboratory.png)

- **The model proposes, the engine decides.** The model never runs code, shell commands or SQL. Success criteria
  are frozen before the first experiment, and only a holdout the designer never sees can accept a result.
- **Your data stays with you.** Rows are never sent to the model. Column names and metrics are sent only if you allow it.
- **Several ideas at once.** From 2 to 6 parallel tracks, judged together by an expert agent.
- **Bounded.** Hard caps on model calls, run time and memory; a queue for the night.
- **Auditable.** Every call, token, experiment and decision is recorded, in ADSL and in your own MLflow.
- **Light.** The live page uses about 55 MB of memory.

## Contents

[Requirements](#requirements) | [Install](#install) | [Set up](#set-up) | [First investigation](#your-first-investigation) |
[Everyday use](#everyday-use) | [The live page](#the-live-page) | [How it works](#how-it-works) |
[Competitions](#competitions) | [Token usage](#token-usage) | [Memory use](#memory-use) | [Reference](#reference) | [Troubleshooting](#troubleshooting) |
[Development](#development) | [License and credits](#license-and-credits)

## Requirements

| Need | Detail |
|---|---|
| Windows 10 or 11 | The only system it has been tested on |
| Python 3.11 or 3.12 | 3.13 and later are not supported yet |
| 8 GB of RAM or more | An experiment starts only with 4 GB free; see [Memory use](#memory-use) |
| About 0.8 GB of disk | For the virtual environment |
| Git | To get the code |
| Claude Code and a Claude subscription | Only for real model calls. Demos and profiles without a model work without them |
| An MLflow server on this machine | Recommended; without one ADSL records to a local file |

## Install

In PowerShell:

```powershell
git clone https://github.com/josematamoros95/adsl.git
cd adsl
py -3.12 -m venv .venv            # or python3.12, if you have no py launcher
.\.venv\Scripts\Activate.ps1
pip install -r requirements.lock  # exact versions; optional
pip install -e .
adsl init --language en           # or es; creates missing config files, never overwrites
adsl doctor                       # checks the installation; makes no model call
```

If Windows blocks `Activate.ps1`, skip it and write `.\.venv\Scripts\adsl.exe` instead of `adsl`, and
`.\.venv\Scripts\python.exe -m pip` instead of `pip`.

See it work at once, with no account, server or data. Open the page in one terminal:

```powershell
adsl ui
```

and give the lab three jobs in another:

```powershell
adsl run-demo --offline --tracks --queue --title "Mill power"
adsl run-demo --offline --tracks --queue --title "Water balance"
adsl run-demo --offline --tracks --queue --title "Pump vibration"
adsl work --pace 6                # seconds per canned reply, slow enough to watch
```

## Set up

Everything personal lives in `config/`, which `adsl init` creates and Git ignores.

### 1. Your data folder (required for your own data)

ADSL only reads tables inside the folders you declare. Create a profile that points to yours:

```powershell
adsl new-profile my_data --data D:\data          # nothing is sent to a model
adsl new-profile my_data_llm --data D:\data --llm # the model sees column names, parameters and metrics; never rows
```

This writes `config/profiles/my_data.yaml`; `data_roots` holds the path, and you can edit it or add more:

```yaml
data_roots: ['D:\data', 'E:\more_data']
```

Tables must be parquet files with a time column. In `adsl run`, pass each file with its **full path**; a file outside
`data_roots` is refused. To convert a CSV: `pd.read_csv("x.csv", parse_dates=["time"]).to_parquet("x.parquet")`.

### 2. A local MLflow server (recommended)

It keeps every run and experiment in one place, where you can compare them and open their files. Leave this running
in its own terminal, with the virtual environment active:

```powershell
mkdir D:\mlflow
$env:OPENBLAS_NUM_THREADS = 1
mlflow server --backend-store-uri sqlite:///D:/mlflow/mlflow.db --default-artifact-root file:///D:/mlflow/artifacts `
  --host 127.0.0.1 --port 5000 --workers 1
```

`--workers 1` is enough for one person. With the thread limit, it cut the memory reserved by one real server from
4.5 GB to 0.4 GB. Then, in `config/settings.yaml`:

```yaml
mlflow:
  tracking_uri: http://127.0.0.1:5000
  experiment: ADSL
```

ADSL does not start the server: it must be running before an investigation starts, or the request is refused. If it
is lost mid-run, results and the report are kept but the verdict cannot be `accepted`. Remote addresses are rejected.
With the default, `tracking_uri: local`, runs go to `runtime/mlflow.db` and `adsl mlflow-ui` prints how to open it.

### 3. Your Claude account (for real model calls)

They are blocked until `real_calls_authorized: true` is set in `config/models.yaml`. Each call then
runs the newest `claude.exe` bundled with the VS Code extension, the one in `PATH`, or `claude_cli.executable`, logged in
through `claude_cli.config_dir`. The child gets an environment built from scratch, no tools, no hooks,
no settings files and no session persistence. The `api` backend raises `NotImplementedError`.

To enable them: install [Claude Code](https://code.claude.com/docs), log in once, check `claude_cli.config_dir`, set
`real_calls_authorized: true` and run `adsl doctor`.

### 4. Other settings

| Yours | How |
|---|---|
| Language | `language` in `config/settings.yaml`, `es` or `en`: reports, texts written by the model and the lab's page |
| Data downloads | Describe your own command in `config/connections.yaml`; then `adsl fetch <name> key=value` |
| Experiments | A plugin with your own job types: see "Projects and plugins" |
| Claude Code skills | `.claude/skills/adsl-lab` files requests with you; put your own in `.claude/skills/local-<name>/`, ignored by Git |

A connection is any program that saves parquet files in `{folder}`: a script, a warehouse client, `curl`.

```yaml
connections:
  sales:
    description: One day of sales from the warehouse
    profile: my_data
    command: ['{python}', 'D:\scripts\download_sales.py', --day, '{day}', --out, '{folder}']
    params: {day: '\d{4}-\d{2}-\d{2}'}     # each value must match its pattern
```

`adsl fetch sales day=2026-01-31` runs it and prints the `--dataset` options for `adsl run`. Only you can start a
download: no model sees or runs a connection. It runs with your permissions and environment, so keep passwords
in your keyring or environment, not in the file.

## Your first investigation

This uses invented sensor data and no model call. The steps are the same with your own table.

```powershell
python docs/example/make_sample.py                      # writes data\pump.parquet
adsl new-profile pump --data data
adsl check-data --dataset data\pump.parquet --target temperature --time-column time
adsl eda --dataset data\pump.parquet --target temperature --time-column time
adsl run "Estimate the pump temperature" --title "Pump temperature" --profile pump `
  --design docs/example/pump_design.yaml --dataset "$PWD\data\pump.parquet"
```

`check-data` and `eda` look for problems and for columns that would leak the answer. The
[design file](docs/example/pump_design.yaml) says what to predict and what counts as success. `run` stops and waits for you:

```text
status: awaiting_approval (stage approval_gate)
to continue: adsl approve <investigation_id>
```

Approve it, then open the report that it prints:

```powershell
adsl approve <investigation_id>
```

| Metric | Validation | Baseline | Training | Holdout |
| --- | --- | --- | --- | --- |
| r2 | 0.9784 | 0.7248 | 0.9786 | 0.9767 |

The criterion, `r2 >= 0.8`, is met. The verdict is still `needs_review`, on purpose: this profile sends nothing to a
model, so no critic reviewed the result and that part is yours. With a profile created with `--llm`, the critic does
it, and you can leave the design to the lab and explore several ideas at once with `--tracks 3`.

![An investigation: its stages, the metric per round against the threshold, and the expert's decisions](docs/images/investigation.png)

## Everyday use

```powershell
adsl run "Objective" --profile demo --max-iterations 3 --max-calls 12
adsl run "Objective" --profile my_data --design design.yaml --dataset D:\data\table.parquet
adsl run "Objective" --profile my_data_llm --dataset D:\data\table.parquet --target temperature --time-column time
adsl run "Objective" --profile demo --tracks 3 --rounds 3   # parallel tracks and an expert
adsl run "Objective" --papers                               # read published papers first
adsl run "Objective" --project my-project                   # learn from this project and teach it
adsl run "What next" --follow <investigation_id>            # build on an earlier one
adsl run "Objective" --queue      # leave it for later, with the same options
```

| Command | What it does |
|---|---|
| `adsl approve <id>` | Continues one that waits for you. Add `--offline` if it was offline, `--note "..."` to redirect, `--no-papers` to skip a search |
| `adsl serve`, `adsl service install\|status\|start\|stop\|remove` | The page and the worker in one process; the same as a scheduled task |
| `adsl queue`, `adsl work [--watch]` | Shows the queue; runs it in order, or keeps waiting for more |
| `adsl status [id]`, `adsl report <id>` | Lists investigations or shows one; prints the path of its report |
| `adsl ui [--port 8765] [--no-browser] [--allow-approve]` | Opens the live page; with the last option, it has approval buttons |
| `adsl quota`, `adsl tokens` | Tonight's calls and run time against the caps; tokens used |
| `adsl check-data`, `adsl eda` | Look at a table before using it |
| `adsl fetch` | Lists your own data connections, or runs one |
| `adsl mlflow-ui` | Prints the address of the MLflow in use |
| `adsl doctor` | Checks the installation |

Commands use the current directory as the ADSL home; set `ADSL_HOME` to override it. In Claude Code, the
`adsl-lab` skill included here files a request with you: "ask the lab whether...".

## The live page

`adsl ui` serves a page on `http://127.0.0.1:8765` that follows investigations while they run: the stages and
the loop, the objective metric per iteration against its threshold, each experiment and its checks, the
critic's review, model calls, tonight's quota and the report. It refreshes every two seconds. Ctrl+C stops it.

**Laboratory** (Laboratorio in Spanish), the start page, shows one animated office shared by every investigation, idle until work arrives. Triage
takes each request from the tray, the librarian goes to the shelf for papers, the planner asks triage, scientists fetch their task from the planner or the
expert, bring back results and walk to a colleague's desk for help, and the critic collects them.
While a local MLflow server answers, the office has an MLflow corner: researchers go there to record each experiment
once ADSL has saved it, and its screen counts the records of the investigation. Bubbles say what each one is doing. All of it follows
the records; only what they do while waiting (games, music, dancing, coffee) is decoration. The whiteboard is a
kanban of the investigations; click a card to open it. The cards below say the same in words. The idea comes from
[Pixel Agents](https://github.com/pablodelucca/pixel-agents); the art is ADSL's own.

After updating ADSL, restart `adsl ui`: an old server cannot read newer investigations.

**Compare runs** lines up the best experiment of every investigation by target and data files. The page warns
when one holdout has been measured many times. For `tabular_regression` each experiment also lists what the
model relies on, possible leakage and data problems; these warnings do not change the verdict.

By default it only reads, and you approve with `adsl approve` in a terminal. To approve with buttons, use two terminals:

```powershell
adsl ui --allow-approve      # opens the page with a key made for this session
adsl work --watch            # works through the queue, approvals first
```

The page then shows what waits for you (the searches, the plan or the expert's decision) with **Approve**, **Ask for
changes** and, for searches, **Continue without papers**. The answer joins the queue, and counts only for the version
that was on your screen. The page cannot start investigations or change limits. Do not share the address with the key.

A running job
saves nothing until it ends, and a run whose process died keeps showing as `running` until the next
`adsl status` or run marks it `needs_review`.

It listens on loopback only, accepts `GET` only (plus that one answer, if you allow it), rejects other `Host` headers and loads nothing from the
network. It has no login, so anyone who can open a connection to this machine's loopback can read it,
including other users signed in to the same machine.

## How it works

```text
validate -> triage -> (papers) -> (eda -> features) -> design -> approval -> execute -> evaluate -+-> critic -> report
                                                         ^                                        |
                                                         +------------- redesign -----------------+
```

| Who | What they do | Model by default |
|---|---|---|
| Triage | Reads the request and says what kind of problem it is | Haiku |
| Librarian | With `--papers`: writes the searches, then summarizes what ADSL found | Haiku, Sonnet |
| Planner | With a table, turns the findings of the EDA into a plan of features. Proposes the design, or one per track | Sonnet |
| Researchers | One per track. They are the engine: each runs a registered job in its own process. One in trouble may ask another for help | Haiku, to ask |
| Expert | Compares all the tracks, drops some, chooses which one to confirm | Sonnet |
| Critic | Looks for reasons not to trust the final result | Sonnet |

Change the models in `config/models.yaml`.

### Outcomes

| Status | Meaning |
|---|---|
| `accepted` | Criteria met on validation and holdout data, reproduced in a second run, no blocking concern |
| `rejected` | Experiments ran, but none met the criteria within the limits |
| `inconclusive` | Criteria met on validation data but not on the holdout |
| `needs_review` | A person must look: failed call, exhausted quota, cap, interruption, blocking concern, or no critic |
| `failed` | No experiment produced measurements, or an internal error |
| `awaiting_approval` | Paused; continue with `adsl approve` |

Acceptance criteria are frozen by the first design. The designer never sees holdout values, and once
the holdout has been used for a verdict the loop ends. An interrupted run is not resumed: the next
command marks it `needs_review`.

## Token usage

ADSL records the tokens of every model call, with its stage, model, investigation and time.

```powershell
adsl tokens                                # by night, for the last 30
adsl tokens --by investigation             # or stage, or model
adsl tokens --nights 7 --csv tokens.csv    # one row per call, for a spreadsheet
```

```text
since the night of 2026-01-01
  calls        input       output  stage
      6       34,366        8,259  expert
      4       17,532        7,470  critic
     10       51,898       15,729  total
```

The live page shows tonight's tokens beside the quota and has a "Token usage" page; each report states its own.
Input includes what was written to or read from the prompt cache. A call that times out may use tokens without
reporting them; those calls are counted apart. The caps in `config/models.yaml` limit calls and time, not tokens.

## Memory use

Measured on one machine, in resident memory:

| Process | Memory |
|---|---|
| `adsl ui`, or `adsl work --watch` before its first job | about 55 MB |
| An investigation in progress (mostly the MLflow client) | about 160 MB |
| Each experiment, only while it runs | 140 to 200 MB with small tables |
| MLflow server with `--workers 1` | about 500 MB |

To use less:

- Start MLflow with `--workers 1`; the default is four, each a full copy of the server. Or use `tracking_uri: local`,
  which needs no server.
- Lower `max_parallel_jobs` in `config/execution.yaml`: 1 runs the tracks one after another.
- Prefer `adsl work` to `adsl work --watch` if requests are rare: it ends when the queue is empty.
- Close the page's tab when you are not looking. A hidden tab neither animates nor asks for data.

`memory_limit_mb` and `min_free_ram_mb`, both 4096, are guards, not reservations: an experiment that grows past the
first is stopped, and none starts with less free memory than the second. Lower them for a small machine.

## Reference

### Design file

Required by profiles that disable the LLM; optional elsewhere.

```yaml
hypothesis: Shallow boosting explains most of the variance.
rationale: Baseline for later comparisons.
job_type: synthetic_regression
parameters: {n_samples: 1000, n_estimators: 200, max_depth: 5}
objective_metric: r2
acceptance_criteria:
  - {metric: r2, op: ">=", threshold: 0.8}
```

### Parallel tracks and the expert

`--tracks N` (2 to 6) works on several explanations at once instead of one experiment at a time:

```text
plan -> approval -> run every track -> evaluate -> expert -+-> chosen one, on the holdout -> critic -> report
                         ^                                 |
                         +---- next round (--rounds) ------+
```

A planner proposes different tracks. Up to `max_parallel_jobs` of them (`config/execution.yaml`, default 3)
run at the same time and share `max_cpu_threads`. Then one expert reviews all of them together: which go on,
which stop and why, what to combine, what was learned, and which experiment deserves confirmation. The
expert can only choose one that met the frozen criteria on validation data; nothing touches the holdout
before that, and only that measurement can accept it. With `--design`, your experiment runs as the track
`Reference` and its criteria and fixed parameters apply to all.

When a track's experiment fails, or its result is more than 25% behind the best, it may ask the best track one
question and try once more before the expert's review. It happens at most once a round, keeps the track's own idea and
is recorded in the report. Turn it off
with `--no-consult`.

With `--talk` (always with `adsl kaggle --team`), each track also has a researcher, a fast model. They study the
EDA, one per track, and after every round each reads its result and what its colleagues said, and writes a
finding, a lesson, a reply and a proposal. The expert weighs all of it against the measurements before deciding:
none of it is evidence, and only the expert's lessons reach other investigations. With `--papers` they may ask,
once, for another search, which waits for your approval like the first. It costs one small call per track and round.
Six tracks that talk leave room for only one expert review in the 30,000 characters that a profile allows by
default: set `max_prompt_chars: 60000` in that profile for four rounds.

You can be the expert's boss: `--review` pauses after each decision. `adsl approve <id>` follows it;
`adsl approve <id> --note "drop the forest, try longer lags"` has it decided again with your guidance. The
same note works while the plan waits for approval. Planning is a model call, so it happens before that
approval, as triage and design do. A run uses one call for triage (unless there is a design), one for the
plan, one per round, one per question between tracks and one for the critic, plus repairs.

### Papers: the librarian

`--papers` gives the investigation a short theoretical basis before anything is planned:

1. The model writes 2 or 3 general searches. ADSL rejects any with codes, tags, column names of the design file, or
   the names of the profile and the data files.
2. **You approve them.** The run waits: `adsl approve <id>` searches, `--note "..."` has them written again and
   `--no-papers` goes on without them. Read them first: ADSL cannot recognize every private name.
3. ADSL, not the model, searches [arXiv](https://arxiv.org) and [OpenAlex](https://openalex.org), keeps the 8 closest
   papers and reads the PDF of up to 3 that are on arXiv. No account or key is needed.
4. The model summarizes what helps and what to avoid. It can cite only papers that ADSL found.

The planner, the expert and the report get the summary with its references. It is a source of ideas, never evidence:
the verdict still depends only on the criteria and the measurements. It adds two model calls. If nothing useful is
found, or a catalogue is down, the investigation goes on. PDFs are read by
[pypdfium2](https://github.com/pypdfium2-team/pypdfium2) in a separate process with limits of time and memory; scanned
pages have no text to read, and tables and formulas lose their layout.

### Projects that learn

`--project my-project` links investigations. When one starts, it receives the expert's lessons and the best experiment
of the last 20 finished ones of the same project and profile, and later ones will learn from it. Without `--project` a
request stands alone: it learns from no other and teaches none. Queued requests learn from those that ran before them.
Verdicts, holdout values and the critic's advice are never passed on, because they would leak held-out results.

Lessons can be wrong or stop being true. They only guide proposals; every experiment is measured again.

### Building on earlier work

`--follow <id>` reuses the data files, criteria and best design of an earlier investigation, and gives the
planner its experiments and the expert's lessons, including those it had inherited. It stays in the same project, if there was one. The critic's advice is
not passed on, because the critic sees holdout values. It shares the same holdout, and every confirmation
is counted.

### Queue

`--queue` stores a request; `adsl work` runs the queue in order, and `--watch` keeps waiting for more. When
tonight's calls, run time or the subscription's quota run out, `adsl work` stops and leaves the rest queued;
with `--watch` it waits instead and goes on where it was, even in the middle of an investigation: until noon,
when the caps start again, or trying the subscription again after one hour and then every two (each try counts
as a call). The time waited is not run time. If the process dies (a restart, a power cut), the next `adsl work`
goes on with that investigation from the start of the stage it was in: finished experiments are not repeated,
but a cut model call may be made again, and counts. After dying four times it is left as `needs_review`.
Ctrl+C in a terminal ends the investigation instead. A
request that needs approval is left waiting and the next one starts. `adsl approve` while the lab is busy
joins the queue, ahead of new requests. `adsl queue --cancel <n>` removes a pending one.

### Keeping the lab open

`adsl serve` is the page and the worker in one process. To have it always, without windows:

```powershell
adsl service install      # a scheduled task, ADSL: starts now and 30 seconds after you sign in
adsl service status       # whether it, its worker and its page are alive, and where its log is
adsl service stop         # closes it until you start it; what was running goes on then
adsl service start
adsl service remove
```

It needs no administrator. It is a task of yours and not a Windows service, because a service runs with another
account, without your Claude login; so it is closed while you are signed out. If
it dies, Windows opens it again within five minutes. While something runs, the computer does not sleep by itself, also on battery; closing the lid or running
out of battery still stops it. With an empty queue it makes no model call. The task belongs to one folder (the
one in `ADSL_HOME`) and uses the environment that installed it: for a lab that does not change while you edit
the code, install ADSL there without `-e`.

### Variants: many configurations in one investigation

One investigation answers one question (data, target, split, criteria). To compare models,
hyperparameters or feature sets for it, add `variants` to the design file instead of starting one run each:

```yaml
parameters: {target: temperature, time_column: Timestamp, exclude: ["temperature.SP*"]}
variants:
  grid:                      # every combination
    model: [hist_gradient_boosting, random_forest]
    max_depth: [3, 6, 10]
  sets:                      # optional named groups, each crossed with the grid
    all: {}
    without_flows: {exclude: ["FLOW*"]}
```

That is 12 iterations (at most 100), each an MLflow child run. A list in a set is added to the design's
list, so its exclusions always apply. Target, time column and split cannot vary. Variants are scored on
validation data only; the best one that meets the criteria is run once more and only then measured on the
holdout. One approval and one critic call cover the whole set, and designing it takes no model call. A
variant that fails does not stop the others. The run time cap (`--max-minutes`, default 60) covers all of them.

### Tables in parquet

The `tabular_regression` job predicts one numeric column of a time-stamped table, split in time order. It
comes with the profiles that `adsl new-profile` creates. Pass every part file with
its own `--dataset` (at most 20). The design file names `target` and `time_column`, and lists in `exclude`
any column derived from the target.

Besides two tree ensembles there is a `ridge` model, and any model can use the past of the features most
correlated with the target (`lags`, `rolling_windows`, `top_features`), drop sparse columns (`max_missing`)
or train on the latest part of the training period (`recent_fraction`). Lags count rows, so they stretch
over gaps in time. Every run also explains its validation errors: by quarter of the period, by level of the
target, how much is a constant offset, and which inputs moved since training. The expert reasons from that.
Set `previous_value_known: false` in the design file if the target is not measured in operation: otherwise a model must beat repeating its last value. Only you can set it, never a model.

### Exploratory analysis before the plan

With a table, the `eda` stage runs before any design. The engine measures the table in its own process, with no model
call, and the planner receives the profile: missing values, frozen signals, outliers, correlations, signals that lead
the target, possible leakage and what changed along the training period.

- **Training rows only.** It cuts the table with the same code as the job and reads nothing from validation or the
  holdout. With `validation_periods`, the earlier validation periods are left out too. What moved in validation is
  known later, from the error analysis of each experiment. The data warnings of a job also speak of training only.
- **The question comes first.** The target, the time column and the split decide which rows are for training. They come
  from the design file or from `--target` and `--time-column`, with the default split (60/20/20), and then no model can
  change them. A table without either is refused. Without `--time-column` the split is random. A numeric target is a
  regression, and text or true/false a classification; for numeric classes, write a design file.
- **Never rows.** The model gets column names and statistics, and only if `data_policy` allows `metrics`. Texts are
  never named.

Without a table, or with images, there is no `eda` stage. `adsl eda` is another thing: a report for you, which also
shows the later periods.

### The team studies the data

Then, unless you say `--no-explore`, the team studies what was measured:

```text
eda -> data quality -> relations -> process -> their questions are measured -> critic -> feature plan
```

Images are measured here, on training and validation, never on the holdout. Three researchers read those measurements
in turn, each with what the earlier ones found, and may ask for more from a fixed list. The critic questions the
findings. For a table, the feature plan below closes the study. For images, or with `--no-features`, the expert writes
an agreement: what to clean, which relations matter, which features and models to try. The planner and the expert start
from it, and the page and the report show it. The model receives column names and
statistics (levels, ranges, correlations), never rows or text values. It takes 5 model calls; with `--no-explore` the planner gets the EDA alone. A
sweep of `variants` only gets the measurements.

### The feature plan

With a table, one model call turns the findings into a plan of features and preprocessing, and you approve it together
with the design. It is data, not code, and takes only these operations:

| Operation | What it does |
|---|---|
| `lag`, `diff` | The value some rows before, and the difference with it |
| `rolling_mean`, `rolling_std` | Over the last rows, the current one included |
| `ratio` | One column divided by another |
| `impute` | Fills gaps with a `median` or a `series_median` of training, or with `forward_fill` |
| `clip` | Limits a column to two quantiles of training |

- **Justified.** Each step cites a finding of the EDA. ADSL rejects a step if that finding says nothing about its columns.
- **Causal.** Steps never look at a later row, learn only from training rows, stay inside each series and can never read
  the target. Clipping and imputing go first; the other steps are computed from the result.
- **One base, one variation per track.** A proposal names a `feature_set` of the plan and the engine writes its steps.
- **Adjustable, but not the exclusions.** After a round, the expert or a redesign may choose another set or give its own
  `steps`. The excluded columns, from your design file or from the approved plan, cannot change.

With `--tracks`, `adsl approve <id> --note "..."` has the features and the design planned again. `--no-features` leaves
the stage out. It is one call, or none extra when the team studies the data, because it takes the place of the agreement.
If no valid plan comes out, the investigation goes on without it and says so. A design file can also give `steps`.

Everything else is chosen from a fixed catalogue, checked before it runs:

| Step | Options |
|---|---|
| Cleaning, training rows only | `drop_zero_runs`, `drop_flat_runs`, `drop_outliers` |
| Gaps in the inputs | `impute`: `median`, `series_median`, `forward_fill` |
| Features | `calendar` (hour, weekday, weekend, month, day of the year, and `elapsed_days` to follow a trend), `categorical`, `history` (usual target of a group, without the row's own period; only in your design file, because it reads the target), `log_features`, `interactions`, `lags`, `rolling_windows`; `features` picks a subset |
| Several series in one table | `series`: the columns that tell them apart |
| Models | `hist_gradient_boosting`, `random_forest`, `extra_trees`, `ridge` |
| Grid search, required in model proposals | `grid`: `standard`, for a track that only compares sets of features, or its own lists of up to 24 combinations (12 in forests). With `standard` or `expand_grid`, a best value at the edge makes the search go on that way, 8 fits at most. Chosen inside training, never on validation; the team reads the lowest error with each value |

`target_transform: log1p` in the design file measures everything on log(1 + target), so `rmse` is the RMSLE.

## Competitions

`adsl kaggle` takes a folder with the CSV files of a competition and ends in a `submission.csv`, without stopping:

```powershell
adsl kaggle C:\data\ashrae --target meter_reading --metric rmsle --about "Hourly energy use of 1,449 buildings."
```

The folder needs `train.csv`, `test.csv` and one file with `submission` in its name; any other CSV is a table that
may be joined. You download the data and upload the result: ADSL never contacts Kaggle.

1. **Tables.** A model says how to join them, from names, kinds and counts. ADSL refuses a join that would repeat a
   row, leaves out the columns that `test.csv` lacks and cuts the data in parts of about a million rows that keep
   each group (a building, a shop) whole.
2. **Search.** EDA, feature plan, parallel tracks and expert work as always, on the first part.
3. **Submission.** After the verdict, the best experiment is trained again on every part, with nothing hidden, and
   predicts its test rows. The file is written only if every id of the sample has exactly one finite prediction. It
   is made even when the criteria were not met; the report says which experiment is behind it.

What is different from a normal investigation:

- Starting the command approves the plan. Criteria stay frozen, the holdout stays hidden, and the limits of calls,
  memory and time stay the same.
- The team decides which parts of the date to use. The EDA tells it whether the target goes up or down with the
  days gone by, also among rows of the same series, month and hour, and in what the other inputs leave unexplained;
  `elapsed_days` lets a model follow that.
- A model may use `history`, the usual level of the target in a group. It is learned from training rows only.
- When the test rows cover seasons that the end of training does not show, validation and the holdout are whole weeks
  spread over training (`split: weeks`). The model also learns from later weeks, so the local error may be optimistic.
- The criterion is your `--goal` or, without one, the error of always predicting the mean in training. It is only
  a minimum: like any experiment, the chosen one must also beat the baseline on validation and on the holdout.

It works for numeric targets judged by `rmsle`, `rmse` or `mae`. The first run creates the profile `kaggle-<folder>`,
which lets models see names of tables and columns, and metrics. `--team` adds a researcher per track, who talk every round, and `--queue`
leaves the run for `adsl work`. `--papers` adds the librarian: it is the only thing that stops a competition, until you
approve its searches on the page or with `adsl approve <id>`.

## Kinds of data

| Data | Job type | Split |
|---|---|---|
| Table with dates, a number to predict | `tabular_regression` | in time order |
| Table without dates, a number | `tabular_regression` without `time_column` | random |
| Table, a class to predict | `tabular_classification` | in time order, or random with the same shares of the classes; `group_column` keeps together the rows of a patient or a machine |
| Small images, a class | `image_classification` | the one of the data, or random |

`adsl new-profile name --data folder --llm` makes a profile for tables, and `--kind images` for images. Images come
as `.npz` (arrays `images`, `labels` and an optional `split`: 0 training, 1 validation, 2 holdout) or as `.zip`
with a folder per class, optionally inside `train/`, `validation/` and `test/`. The team studies some twenty
numbers measured on each image, never the pixels or the names of files and classes. The networks need PyTorch;
the CPU version is enough and small: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
A training that would not fit its time limit is refused before it starts. Text, audio and long signals are not
supported yet.

## Starting again with what was learned

`--cycles 3` lets the team start again, up to three cycles in total, when an investigation ends rejected or
inconclusive. The expert proposes to start again or to stop, the critic objects, the expert answers if they
disagree, and triage gives the next cycle its focus. The new investigation keeps the data, the question and the
criteria. Its researchers and planner receive the lessons, the objections, the earlier study, and where the best
model failed (by month, by group and by series), and the best experiment is their reference. A person approves
each plan, unless `--autonomous` says that the approval of one covers the next ones. `adsl work` runs the cycles.

A cycle is told whether the result held on the holdout, never a value measured there. If it did not hold,
validation becomes the mean of several periods (`validation_periods`), each trained only on what came before
it. Every cycle that reaches the holdout has looked at it once more, which the report counts: confirm the last
result on new data. `--follow <id>` does the same by hand.

### Data exploration

`adsl eda` writes `reports/eda/<id>/report.md` (to share) and `eda.json`, shown under "Data
exploration" in the dashboard: column profile, the target over time, shifts between periods, signals that lead
the target (training period only) and suggested exclusions. It is computed locally and calls no model.

### Limits

- **Quota** (`config/models.yaml`): calls per night, calls per investigation, and run time per night. A
  night runs from noon to noon in the configured time zone. Calls are recorded before they are made,
  so a crash still counts. A quota-exhausted reply stops the run without a retry. Offline runs are
  counted separately.
- **Jobs** (`config/execution.yaml`): each runs in a spawned process. The parent kills the whole process
  tree on timeout, when its memory exceeds the limit, or when system RAM is critically low. Memory is
  polled, so a very fast allocation can briefly overshoot the limit.
- One investigation at a time, enforced by a file lock that the OS releases if the process dies.

### Projects and plugins

For your own job types, write `config/profiles/<name>.yaml` by hand:

```yaml
name: my_project
plugins: [my_project.adsl_jobs]     # importable modules exposing JOB_TYPES
job_types: [my_backtest]            # only these can run
data_roots: ['D:\data\my_project']  # datasets must resolve inside these
approval_required: true
data_policy:                        # everything is denied unless listed
  llm_enabled: true
  allowed_payload: [metadata, metrics]
```

`metadata` covers the title, objective, parameter schemas and triage; `metrics` covers measured values
and hypotheses. Dataset contents and paths are never placed in a prompt.

A plugin defines `JobType` objects next to their `run` function; see
`src/adsl/jobs/synthetic_regression.py`. Packages can instead use the `adsl.job_types` entry point
group. Import heavy libraries inside `run`, so that listing the job stays light. Keep parameter bounds tight: they are what limits the model's choices.

### Files

| Path | Contents |
|---|---|
| `runtime/adsl.db` | Investigation state, timeline, call ledger |
| `workspaces/<id>/iteration-NN/` | Job outputs, `job.log`, `result.json` |
| `reports/<id>/report.md` | One-page report |

### Security notes

- **Plugins are trusted code.** They run with your user's permissions. ADSL checks declared dataset
  paths and detects modified inputs after the fact, but it does not sandbox a plugin's file or network
  access.
- **Keep ADSL inside your user folder**, such as `C:\Users\you\adsl`. Folders created directly in `C:\` can usually be
  changed by every account on the machine, and whoever changes `config/` or the code runs programs as you.
  `adsl doctor` warns about it.
- **Run it only in folders you trust.** It obeys the `config/` of the current folder.
- **Only `--papers` uses the internet** besides the model and your own connections: it sends the searches you approved to
  arXiv and OpenAlex, over HTTPS, and nothing else.
- Titles, objectives and design files are your text. With an LLM-enabled profile, they are sent to the model.
- Credential redaction is pattern-based and best-effort.
- Admin-managed Claude Code settings, if any exist, still apply to the child process.

### Updating models

Check the [models overview](https://platform.claude.com/docs/en/models/overview), then edit `models` in
`config/models.yaml`. After a Claude Code update, `adsl doctor` confirms that the required flags still exist.

## Troubleshooting

| Message or symptom | What to do |
|---|---|
| `path must be absolute` | Give the full path in `--dataset`, for example `"$PWD\data\table.parquet"` |
| A dataset is refused as outside the data roots | Add its folder to `data_roots` in the profile |
| `MLflow does not answer at ...` | Start your server, or set `tracking_uri: local` |
| `... MB RAM free, 4096 required` | Close programs, or lower `min_free_ram_mb` in `config/execution.yaml` |
| `not authorized` | Real calls are off: see [Your Claude account](#3-your-claude-account-for-real-model-calls), or add `--offline` |
| An investigation says `running` but nothing runs | Its process died. `adsl status` marks it `needs_review` |
| The page says it was saved by another version | Restart `adsl ui` after updating ADSL |
| `pip install` cannot replace `adsl.exe` | Close `adsl ui` and `adsl work` first |

## Development

To report a security problem, see [SECURITY.md](SECURITY.md).

```powershell
pip install -e ".[dev]"
pytest -n 4          # fully offline; a few minutes
ruff check src tests
```

`src/adsl/orchestration` holds the state machine, `execution` the supervised jobs, `llm` the model gateway, prompts and
token ledger, `jobs` the built-in experiments, `dashboard` the live page and `reporting` the reports. The logo is
explained in [docs/brand](docs/brand/README.md).

## License and credits

[MIT](LICENSE). Text adapted from [ECC](https://github.com/affaan-m/ecc) keeps its notice in
[THIRD_PARTY.md](THIRD_PARTY.md). These projects inspired the design; none of their code or art is included:
[AIDE](https://github.com/WecoAI/aideml), [The AI Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2),
[RD-Agent](https://github.com/microsoft/RD-Agent), [autoresearch](https://github.com/karpathy/autoresearch),
[pi-autoresearch](https://github.com/davebcn87/pi-autoresearch),
[autoresearch for Claude Code](https://github.com/uditgoenka/autoresearch),
[Pixel Agents](https://github.com/pablodelucca/pixel-agents) and
[agent-virtual-office](https://github.com/KbWen/agent-virtual-office).
