# Contributing

Found something faster, a fix, or a setting we missed? Share it. This recipe gets better when people run it on their own cards.

## Ways to help

| you have | do this |
|---|---|
| A benchmark number (yours, other card, other settings) | Open an issue with the **New result** template |
| Something broke | Open an issue with the **Bug** template |
| An idea you haven't tested yet | Open an issue with the **Idea** template, or start a Discussion |
| A tested change (patch, script, setting) | Open a pull request |

## The one rule for numbers

A number without its command is a rumor. Every result needs:

1. The exact command line.
2. Every environment variable you set (`GGML_SYCL_*`, `LD_LIBRARY_PATH`, and so on).
3. The raw output, pasted as text, not a screenshot.
4. Your hardware, driver, kernel and container image.
5. How many runs, with the first (cold) run dropped.

We only add a number to `RESULTS.md` once someone else can run your command and get close to it.

## Pull requests

- One change per pull request.
- Show before and after on the same box, same settings, only your change different.
- If you change a patch, run `test-backend-ops` for the ops it touches and paste the pass count.
- If quality could be affected, include perplexity or a task check. Faster but wrong is not a win.
- Credit goes in the commit and in `RESULTS.md` next to your number.

## Be decent

Be kind, assume good faith, and argue with data, not with people.

By contributing, you agree your work is released under this repo's MIT license.
