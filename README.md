# Sound Localization with Reinforcement Learning

Final project for CS 138 (Reinforcement Learning).

A simulated head (the MIT KEMAR dummy head, in pyroomacoustics rooms) turns left and right to find a sound. On each step the agent hears two numbers: the timing difference between the ears (ITD) and the loudness difference (ILD). A sound dead ahead and one dead behind sound the same, so the agent has to turn to tell them apart. We train a SARSA agent, with a table and with a small neural network, and study whether it finds the source in rooms it never trained in, how the learning rate, the exploration rate, and the room affect how well it does, and what the network changes. Everything is simulated; there is no hardware.

**Status (2026-12-15):** two experiments, each trained in four rooms and tested in four others. E1 is tabular SARSA at four learning-rate and exploration settings, 30 runs each. E11 is deep SARSA, 30 runs. Run them with `uv run python -m soundloc.experiments.e1 --workers 8` and `uv run python -m soundloc.experiments.e11 --workers 8`; `uv run python -m soundloc.analysis` then builds every figure and table in `report/`. The final report is being written: Background, the abstract and the conclusion are still to do. The hand-written baseline rules are deferred (D61).

## Team

| Name            | GitHub                                     |
| --------------- | ------------------------------------------ |
| Jake            | [@djake](https://github.com/djake)         |
| Harris Davidson | [@hrrs](https://github.com/hrrs)           |
| Rachel Ellinger | [@rellin01](https://github.com/rellin01)   |

## Start here

1. [`spec/README.md`](spec/README.md): how the spec works and where things stand.
2. [`spec/spec.md`](spec/spec.md): the research question, the experiment, and every setting.
3. [`spec/tasks.md`](spec/tasks.md): the build plan and what was built.

Why each choice was made is in [`spec/decisions.md`](spec/decisions.md).

## Repository layout

```
spec/
  README.md           How we work on the spec; start here
  spec.md             The one living spec: what is true now
  decisions.md        Why: one line per decision (D1, D2, ...)
  tasks.md            Build order, review policy, agent briefs
  components/         Build-level detail, one file per component
spikes/               Throwaway tests that produced the evidence; each has a RESULTS.md
  shared_tables/      The nine room tables the build uses (committed, about 23 MB)
report/
  main_proposal.tex   Project proposal (deliverable 1)
  main_final.tex      Final report (deliverable 2)
  rubric.md           The course's grading rubric for the final report
  references.bib      BibTeX references, shared by both
  Makefile            latexmk build targets
  figures/, tables/   Built from runs/ by soundloc.analysis
pyproject.toml        Python package and dependencies; uv.lock pins exact versions
soundloc/             The project's code
tests/                Tests, named after the spec's acceptance tests (AT…)
runs/                 Each run's config, summary and saved policies (raw evaluation files stay local)
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/), which manages both Python and the packages. You don't need to install Python yourself: uv downloads the right version (3.12, set in `.python-version`) the first time.

**Install uv once:** `brew install uv` on macOS, or `curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS and Linux. Windows instructions are in [uv's docs](https://docs.astral.sh/uv/getting-started/installation/).

**Then, from the repository root:**

```sh
uv sync                    # create .venv with Python 3.12 and exactly the versions in uv.lock
uv run pytest              # run the tests (the fast ones; see below)
uv run python <script>     # run anything else inside the environment
```

`uv run` always uses the project's `.venv`, so there is nothing to activate. If you prefer an activated shell, `source .venv/bin/activate` works as usual. In VS Code, choose `.venv/bin/python` as the interpreter.

**Things to know:**

- **Run `uv sync` after every pull.** It brings `.venv` in line with `uv.lock` and is quick when nothing changed. (`uv run` does this too, automatically.)
- **Adding a package:** `uv add <package>`, or `uv add --dev <package>` for test-only tools. Commit the changed `pyproject.toml` and `uv.lock` together. Don't `pip install` into `.venv`: the next `uv sync` removes anything not in the lockfile.
- **Optional extras.** The build needs only numpy and scipy. Checking the tables against the raw head data (test AT5) also needs pyroomacoustics and the packages that read the KEMAR file: `uv sync --extra acoustics`. Their versions match the ones the spikes ran with.
- **Slow tests.** `uv run pytest` skips tests marked slow: those that need the KEMAR download or train for minutes. Run them with `uv run pytest -m slow` (after `uv sync --extra acoustics`), or everything with `uv run pytest -m ""`.
- **Rerunning a spike.** The spikes have their own exact package list, [`spikes/requirements.txt`](spikes/requirements.txt), which includes matplotlib. Run them with it layered on top, without changing `.venv`: `uv run --with-requirements spikes/requirements.txt python spikes/<spike>/<script>.py`. Where a spike's RESULTS.md says `.venv/bin/python`, use this instead.
- **An existing `.venv`** made with `python -m venv` is fine to replace: `uv sync` rebuilds it.

The KEMAR head data (about 125 MB) downloads automatically the first time pyroomacoustics needs it. The build itself needs only the committed tables in `spikes/shared_tables/tables/`. Rerunning a spike from scratch rebuilds its tables, which takes from minutes to a couple of hours; each spike's RESULTS.md says how.

## Building the report

The proposal and the final report are separate documents, matching the
course's Overleaf template: `report/main_proposal.tex` and
`report/main_final.tex`. They share `references.bib`. Text written for the
proposal (introduction, background) is carried into the final report by
copying it over.

### Install requirements

You need a TeX distribution that provides `pdflatex`, `bibtex` and `latexmk`,
plus `make`. The report only uses standard packages (`natbib`, `graphicx`, `array`), which
every distribution below includes.

**macOS**

```sh
brew install --cask mactex-no-gui    # full TeX Live, ~5 GB
```

Or, for a smaller install (BasicTeX, ~100 MB):

```sh
brew install --cask basictex
eval "$(/usr/libexec/path_helper)"   # or open a new terminal
sudo tlmgr update --self
sudo tlmgr install latexmk
```

`make` comes with the Xcode Command Line Tools (`xcode-select --install`).

**Ubuntu / Debian**

```sh
sudo apt install texlive-latex-base texlive-latex-recommended latexmk make
```

**Windows**

Install [MiKTeX](https://miktex.org/download) (it installs missing packages on
demand) and [Strawberry Perl](https://strawberryperl.com/), which `latexmk`
needs. Then run the `latexmk` commands below directly, or use `make` from WSL or
Git Bash. Alternatively, use WSL and follow the Ubuntu instructions.

Check the install:

```sh
pdflatex --version
latexmk -v
```

### Build

```sh
cd report
make proposal          # -> report/build/main_proposal.pdf
make final             # -> report/build/main_final.pdf
make                   # both
make watch-proposal    # rebuild on every save (also watch-final)
make clean             # remove build output
```

Without `make`:

```sh
cd report
latexmk -pdf -outdir=build main_proposal.tex
```

Build output goes to `report/build/`, which is git-ignored.

### Editor and Overleaf

- **VS Code:** the [LaTeX Workshop](https://marketplace.visualstudio.com/items?itemName=James-Yu.latex-workshop)
  extension uses `latexmk` and builds on save.
- **Overleaf:** upload the contents of `report/` and set the main document
  (Menu → Main document) to `main_proposal.tex` or `main_final.tex`. These
  files and `references.bib` start from the course's
  [Overleaf template](https://www.overleaf.com/project/5bd749283ef78423cd076886).

## License

[MIT](LICENSE)
