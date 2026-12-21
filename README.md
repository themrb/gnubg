# GNU Backgammon, with faster evaluation

An unofficial fork of [GNU Backgammon](https://www.gnu.org/software/gnubg/) (gnubg). This branch is GNU's master of
2026-12-17 (`67fbf702`) and four commits that make evaluation faster without changing any result.

| Build | 2-ply analysis of four matches | |
|---|---|---|
| GNU, `--disable-simd` | 10.8 s | |
| GNU, configure's default (AVX) | 8.8 s | 1.2 times as fast |
| This branch, configure's default (AVX) | 5.9 s | **1.8 times** as fast; 1.5 times GNU's default |

Ryzen 5 5600X, one thread, gcc 13. The first row matters because the
[Python package](https://github.com/StonesAndDice/gnubg-pypi) is built without SIMD. The text and SGF exports of those
analyses are byte for byte the same as those of GNU's default build.

## The four commits

1. `CalculateHalfInputs()` works from bit masks of the two boards. The function is 3.6 to 4 times as fast.
2. The AVX neural net keeps its hidden sums in registers.
3. Evaluation cache entries are prefetched before they are looked up.
4. `SanityCheck()` counts by quadrant only when there is no contact.

To use them on another copy of gnubg: `git format-patch 67fbf702..HEAD~1`, then `git am`.

## Branches

- `master`: the above.
- `analysis`: the same speed-ups, fixes that can change an answer slightly (evaluation cache keys, move ordering,
  Jacoby rule in rollouts, the money session's confidence interval), and new settings, off by default:
  `set analysis movethreads N` (several threads on one move), `set analysis replyrolls` and `set analysis luckreply`.
  Each commit says what it does. [gnubg-pypi](https://github.com/themrb/gnubg-pypi) is this branch from Python.

## Good to know

- The changes were written by an AI assistant (Claude) and checked by comparing outputs. The GNU mailing list doesn't
  take AI-written patches, so please don't send them there.
- Not tested: the GTK interface, clang, MSVC and ARM.
- Changed from GNU's version in December 2026. Licence: GPL version 3 or later, as gnubg (`COPYING`).
- Build as usual: `./autogen.sh && ./configure && make`. GNU's own notes are in `README` and `INSTALL`.
