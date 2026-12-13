# Configuration

Press `e` in AIHawk to change these on the screen. AIHawk reads `aihawk.yaml` in its folder, `~/.aihawk` by default, or the folder in the `AIHAWK_HOME` variable: give each person their own folder and they get their own CV, answers, browser sign-ins and job list. A missing file, or a missing key, takes the default below. Restart `aihawk` after you edit the file.

Loading a resume rewrites this file, and the rewrite drops the comments you put in it, so keep your notes elsewhere.

## A trial that sends nothing

Set `AIHAWK_DRY_RUN=1` to stop before AIHawk clicks the final send control. AIHawk marks the job as blocked and saves a screenshot. The browser still visits the site and fills in the form. Use a test CV to try a plugin.

## Data and privacy

The OpenAI fork creates no installation ID and collects no usage events. It disables data reporting in the Firefox sessions it starts. It no longer writes a log of browser actions, including during dry runs.

AIHawk downloads job data from the configured database and checks job pages for availability. It sends OpenAI the content needed to plan searches, score jobs and fill forms, including your CV and relevant page content. Both API paths set `store=false`. Employers, mail providers and other sites you visit handle the requests they receive under their own policies.

Your job history, screenshots, sign-ins, estimated costs and error logs stay in your AIHawk folder. Older versions may have left a file named `data/trace.log` there with private form content.

## What it costs

Press `s` to see the estimated cost of each application. AIHawk calculates it locally from the token usage in OpenAI's replies, including cached input. The estimate covers calls made for that form. It excludes search planning, job scoring and models without prices in `PRICES` in `src/aihawk/llm.py`. The default reasoning effort is `high` for forms and plans and `medium` for scoring.

## The accounts it made

A site that needs a candidate account, such as Workday, gets one made with your email and the `account_password` from your answers. Which sites have one is kept in the `accounts` table of `data/jobs.db`, by host, so the next form on that site signs in instead of registering again. Nothing asks you to sign in by hand.

## Your answers

What the forms are told about you beyond the CV (email, phone, location, links, and anything you add) lives in the `answers` table of `data/jobs.db`, the SQLite file in the AIHawk folder. Press `e`, then "Your answers", to see, change or add them; an answer you gave is kept when a new resume is read. AIHawk stores your mailbox provider separately from the answers it shares with the model. Connect Gmail or Outlook at startup or in "Your mail" under Settings to let the browser read sign-in codes. AIHawk makes an `account_password` the first time it starts and keeps it there: the one password it uses on job sites that need an account, such as Workday, so you can sign in to those sites yourself. It is kept sealed, encrypted with a key in `data/secret.key`, and shown plain under "Your answers". The `answers.yaml` of earlier versions is read once, brought into the table and renamed `answers.yaml.imported`.

| Key | Default | What it does |
|---|---|---|
| `goals` | empty | What you are looking for, in your own words. The model that scores the jobs reads it. |
| `database` | `https://huggingface.co/datasets/feder-cr/jobs/resolve/main/library/manifest.json` | Where the job database is: the URL of its `manifest.json`, or the path of a local one. AIHawk downloads into `data/library` the chunks the search's days need, the newest jobs first; after that, only what changed. |
| `max_age_days` | `15` | How many days back a search looks; "Posted within (days)" in Settings. AIHawk downloads only the part of the database these days need, all of it before the first search. The database holds the last 30 days, so a larger number finds nothing more. A posting its source does not date is dated by the day the database first saw it. |
| `model` | `gpt-6.2-sol` | Fills the application forms, through the Responses API. Needs tools and images. |
| `quick_model` | `gpt-6.2-sol` | Writes the search plan from your CV, and the other short calls of a search. |
| `decision_model` | `gpt-6.2-sol` | Answers for each posting whether it is in line with you; how sure it is makes the score, from 1 to 5. |
| `filters.include` | empty | Title words to search for. With no `plan`, each word is one title. AIHawk asks for a resume until there is a CV and at least one of these. Reading a resume writes this and `plan`, and the Settings screen does not offer them: a different search comes from a different resume. |
| `filters.exclude` | empty | Whole words: a posting whose title has one of them is left out. |
| `filters.locations` | empty | Places a posting's location must name, as whole words. |
| `filters.countries` | empty | Countries. A posting in one of them passes. With `locations`, a posting that names one of those places passes only if its country is empty or one of these. |
| `filters.cities` | empty | Cities. A posting whose location names one ranks higher; others are not left out. |
| `filters.plan` | empty | The title plan, with `nodes` and `arcs`. Each node has an `id`, a `weight` and `forms`, the wordings with their weights; a node of weight 0 only conditions the arcs. Each arc has `when` or `unless` (a node or a phrase in the title) and `then`, a list of `target` and `multiplier`; the target `*` is the whole title. Empty: the plan is `filters.include`. |
