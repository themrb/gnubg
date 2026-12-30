# GNU Backgammon, with faster evaluation

An unofficial fork of [GNU Backgammon](https://www.gnu.org/software/gnubg/) (gnubg): GNU's master of 2026-12-17
(`67fbf702`) and four commits that make evaluation faster without changing any result.

| Build | 2-ply analysis of four matches | |
|---|---|---|
| GNU, `--disable-simd` (as the [Python package](https://github.com/StonesAndDice/gnubg-pypi) is built) | 10.8 s | |
| GNU, configure's default (AVX) | 8.8 s | 1.2 times as fast |
| This branch, configure's default (AVX) | 5.9 s | **1.8 times** as fast; 1.5 times GNU's default |

Ryzen 5 5600X, one thread, gcc 13. The text and SGF exports are byte for byte those of GNU's default build.

Build as usual: `./autogen.sh && ./configure && make`. GNU's own notes are in `README` and `INSTALL`.

## The four commits

1. `CalculateHalfInputs()` works from bit masks of the two boards: 3.6 to 4 times as fast.
2. The AVX neural net keeps its hidden sums in registers.
3. Evaluation cache entries are prefetched.
4. `SanityCheck()` counts by quadrant only when there is no contact.

To use them on another copy of gnubg: `git format-patch 67fbf702..4c031c7c`, then `git am`.

## The `analysis` branch

The same speed-ups, plus:

- fixes that can change an answer: evaluation cache keys, move ordering, the Jacoby rule in rollouts, the money
  session's confidence interval;
- settings, off by default: `set analysis movethreads N` (several threads on one move), `set analysis replyrolls` and
  `set analysis luckreply`.

[gnubg-pypi](https://github.com/themrb/gnubg-pypi) is this branch from Python.

## Good to know

- Written by an AI assistant (Claude), December 2026, and checked by comparing outputs. The GNU mailing list doesn't
  take AI-written patches, so please don't send them there.
- Not tested: the GTK interface, clang, MSVC and ARM.
- GPL version 3 or later, as gnubg (`COPYING`).
