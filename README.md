# Sound Localization with Reinforcement Learning

Final project for CS 138 (Reinforcement Learning).

A simulated head (the MIT KEMAR dummy head, in pyroomacoustics rooms) turns left and right to find a sound. On each step the agent hears two numbers: the timing difference between the ears (ITD) and the loudness difference (ILD). A sound dead ahead and one dead behind sound the same, so the agent has to turn to tell them apart. We train a tabular SARSA agent and study whether it finds the source, and how the learning rate, the exploration rate, and the room affect how well it does. Everything is simulated; there is no hardware.

**Status (2026-12-05):** the spec is complete and merged (PR #20). It is awaiting team review, and every section is still Draft. No code has been built yet. The build is planned as one day of agent-written code (`spec/tasks.md`).

## Team

| Name            | GitHub                                     |
| --------------- | ------------------------------------------ |
| Jake            | [@djake](https://github.com/djake)         |
| Harris Davidson | [@hrrs](https://github.com/hrrs)           |
| Rachel Ellinger | [@rellin01](https://github.com/rellin01)   |

## Start here

1. [`spec/README.md`](spec/README.md): how the spec works and where things stand.
2. [`spec/spec.md`](spec/spec.md): the research question, the experiment, and every setting.
3. [`spec/tasks.md`](spec/tasks.md): the build plan, the review policy, and briefs for launching coding agents.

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
  references.bib      BibTeX references, shared by both
  Makefile            latexmk build targets
pyproject.toml        Python package and dependencies; uv.lock pins exact versions
soundloc/             The project's code
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) to manage Python and its packages. Install it once (`brew install uv`, or see its docs), then from the repository root:

```sh
uv sync                    # creates .venv with Python 3.12 and the locked package versions
uv run pytest              # run the tests
uv run python -m ...       # run anything else inside the environment
```

`uv sync` installs exactly the versions in `uv.lock`, so everyone gets the same ones. To add a package, use `uv add <package>` and commit the updated `pyproject.toml` and `uv.lock`.

The build itself needs only numpy and scipy. Checking the tables against the raw head data (test AT5), or rerunning a spike, also needs pyroomacoustics and the packages that read the KEMAR file: `uv sync --extra acoustics`. These are the versions the spikes ran with, as recorded in [`spikes/requirements.txt`](spikes/requirements.txt).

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
