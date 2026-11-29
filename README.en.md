[中文](README.md)

# NeowMind

NeowMind builds its own reinforcement learning agent for *Slay the Spire 2*: a headless host process loads the unmodified game installed on the user's machine, the training program trains with PyTorch, and the evaluation protocol and experiment design are published before formal training starts.

The project is at an early stage. The repository currently holds the project vocabulary (`GLOSSARY.md`), design decisions (`docs/adr/`) and the tooling that checks the public boundary.

## Relationship to Mega Crit

This project is not affiliated with Mega Crit and is not approved or endorsed by Mega Crit. *Slay the Spire 2* is a work of Mega Crit.

You need your own copy of the game to run this project: [Steam store page](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/). The repository contains no game files, decompiled code, art, audio or game text, and no compiled host or mod is published.

## License

The source code is released under the MIT License; see [`LICENSE`](LICENSE). The weights, evaluation results, game records and curve numbers published by this project are released under the MIT License as well.

Card IDs that appear in the source code, configuration, results or published files belong to Mega Crit and are not covered by the MIT License.

## Development

The training program side uses Python 3.14 and [uv](https://docs.astral.sh/uv/); the test command is `uv run pytest`.

The pre-commit check blocks assemblies, resource packs and files larger than 2 MiB. After cloning, run `git config core.hooksPath .githooks` in the repository root to enable it. The rules live in `tools/check_public_boundary.py`; it only looks at file type and size, so whether game content slipped in must be checked by hand before pushing.
