# GNU Backgammon, faster and with fixes

An unofficial fork of [GNU Backgammon](https://www.gnu.org/software/gnubg/) (gnubg): GNU's master of 2026-12-17
(`67fbf702`), about 1.5 times as fast, with some bugs fixed.

Build as usual: `./autogen.sh && ./configure && make`. GNU's own notes are in `README` and `INSTALL`.

## Faster

Four commits that change no result:

| Build | 2-ply analysis of four matches | |
|---|---|---|
| GNU, `--disable-simd` (as the [Python package](https://github.com/StonesAndDice/gnubg-pypi) is built) | 10.8 s | |
| GNU, configure's default (AVX) | 8.8 s | 1.2 times as fast |
| With the four commits, configure's default (AVX) | 5.9 s | **1.8 times** as fast; 1.5 times GNU's default |

Ryzen 5 5600X, one thread, gcc 13. The text and SGF exports are byte for byte those of GNU's default build.
To use only these on another copy of gnubg: `git format-patch 67fbf702..4c031c7c`, then `git am`.

`set analysis movethreads N` also puts several threads on one move, with the same answers. It is off by default.

## Fixed

- Analysis could depend on what gnubg had looked at before, and on the size of its cache.
- Rollouts under the Jacoby rule could count a gammon with the cube still in the middle.
- The move played could be listed too high among the moves.
- A money session's 95% confidence interval was not around its average.
- A double at the very end of a saved game was not analysed.

## The `analysis` branch

All of this, plus extra figures in the text export (`set analysis replyrolls`, `set analysis luckreply`) and one change
to which moves get a deeper look. [gnubg-pypi](https://github.com/themrb/gnubg-pypi) is that branch from Python.

## Good to know

- Written by an AI assistant (Claude), December 2026, and checked by comparing outputs. One of the fixes is from
  StonesAndDice's gnubg. The GNU mailing list doesn't take AI-written patches, so please don't send them there.
- Not tested: the GTK interface, clang, MSVC and ARM.
- GPL version 3 or later, as gnubg (`COPYING`).
