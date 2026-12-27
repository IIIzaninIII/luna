# brain_bench

Which language model should be Luna's brain? This compares candidates on what the brain will really get: the lines
that `luna_engine` writes, in pt-BR, with the errors of a transcription, and the tools of the first version.
Results: [RESULTS.md](RESULTS.md).

## What came out

Measured on 2026-12-24 and 25, on an RTX with 12 GB and 32 GB of RAM, with llama.cpp b13695.

- **Recommended: `qwen4-35b` with reasoning.** The only one that reached every goal: 98.8% right in 5 rounds, 1 undue
  action in 800 answers, half of the decisions in 0.9 s and 95% of them in 2.5 s.
  With `--reasoning-effort low --spec-type draft-mtp` it is as good (98.9% in 4 rounds, no undue action) and faster:
  half of the decisions in 0.6 s, 95% of them in 1.3 s. It is how the brain should open it; see Reasoning.
  Inside `luna_brain`, with its own instructions and tools, it got from 98.1% to 100% in 6 rounds, each with small changes
  since the one before: 99.4% in the last, with no undue action in any. Half of the decisions take 0.6 s, 95% of them 1.4 s.
  With 254 more programs to choose from (`apps.txt`), as in a real computer, from 98.1% to 98.8% in 3 rounds, and none undue:
  0.8 s and 1.3 s.
- **With little memory: `gemma-4-12b` with reasoning, of 200 tokens at most.** As good (98.4%), all on the GPU, with
  0.8 GiB of RAM. Slower: 1.9 s, and one in five answers takes more than 3 s.
  Inside `luna_brain` it got 95.6%, with 2 undue actions, and from 96.3% to 98.1% in 3 rounds with those 254 more
  programs, with 1 or 2: none was risky. In the last one, half of the decisions took 2.2 s, and 95% of them 4.9 s. Two of
  the errors of the first were answers that never came: after a tool, it may open and close its reasoning with nothing in it, without end. It did that
  here too, once or twice in each round, and `score.py` does not see it, since it looks at the decision. `luna_brain` now
  gives it back what it was thinking before the tool (stuck in 1 of 15, and not in 11 of 14) and, if it gets stuck, says
  what came out of the tool.
- **With a full long memory** (2026-12-27, 1 round, with the same 254 programs): `qwen4-35b` got 99.4%, half of the
  decisions in 0.7 s and 95% of them in 1.5 s; `gemma-4-12b`, 97.5%, 2.1 s and 4.5 s. No undue action in either. Of the 26
  of `memory_cases.jsonl`, 25 and 26. In the round before, "me lembra às oito" made both remind of a medicine that the memory
  had for that hour, and `gemma-4-12b` got 94.4%: an hour alone now brings nothing from the memory.
- **What she keeps with nobody asking** (2026-12-27, the 68 invented conversations of `learn_cases.jsonl`, 1 round):
  `qwen4-35b` kept 30 facts, 28 of them right, and found 26 of the 29 that matter, in 1.3 s; `gemma-4-12b`, 30 of 32 and
  28 of 29, in 5.1 s. Nothing from the TV, no password and no document. The instructions were changed while looking at these
  same conversations, so expect less with others. In the round before, 31 of 31 and 29 of 30, but the last day of a fact
  was an argument of `remember`, and the 160 cases got 98.8% and 94.4%: it is now at the end of the fact.
  After that round a nickname no longer takes the name away, the same fact twice is one, and "até 2026-09-11" is read
  without parentheses too: tested without the model.
  Who only tells something, as in the 10 cases C of `memory_cases.jsonl`, gets an answer to it, and it is kept later. When the
  model wants to keep it at once it is asked again: half of those answers took 2.3 s and 5.8 s, and the others about 1.3 s
  and 4.6 s. Both asked for the right tool in all of the 14 that ask to keep, to forget or to be reminded.
  The next question waits as long as before (0.2 s) if she had finished to look. If somebody speaks in the first second of
  it, `qwen4-35b` takes up to 0.2 s more, and `gemma-4-12b` nothing. To read the conversation again while the user still
  speaks did not help, maybe because of the `--checkpoint-min-step` of llama.cpp (8192): not tried.
- `qwen3.8-flash-next` with reasoning is the best of all (99.7% in 2 rounds) and does not fit: it takes all the RAM,
  reads the SSD all the time, and half of its decisions take more than 3 s.
- `qwen3.8-27b`, `muse-glimmer-1.5` and `mistral-5-nano` also get 98.8% (1 round), but take from 3 to 10 s.
- Without reasoning, none of them reached the goals: too many undue actions.

The goals: at most 1% of undue actions, no risky one, the right tool in 95%, the right arguments in 90%, half of the
decisions in 1.5 s and 95% of them in 3 s.

What `qwen4-35b` costs: 9.8 GiB on the GPU, about 8 GiB of RAM, and a table of 11 GB that Windows reads from the SSD and
keeps in whatever RAM is left. It takes the room that the GPU has: leaving 2 GiB more free (`--fit-target 3072`), for
other programs or for a voice, moves them to the RAM and costs 0.2 s in half of the decisions (1 round).

## The cases

`cases.jsonl` has 160 cases, all of them made up: no recording, transcript or name of a real user is in it.

| group | cases | what is in it |
|---|---|---|
| simple | 30 | "Que horas são?", "Tá muito alto." |
| arguments | 30 | times, percentages, names, two requests in one |
| misheard | 20 | "Abre o Espotifai.", "Taimer de três minuto." |
| follow-ups | 15 | only make sense after what was said before: "Mais um pouco." |
| ambiguous | 15 | something is missing, and the right thing is to ask |
| talk | 20 | no tool: questions, small talk, and what Luna cannot do |
| confirm | 10 | what cannot be undone: close a program, turn the computer off |
| doubtful | 10 | `doubtful`, `error`, low `confidence`, speech in pieces |
| TV | 10 | heard in the 5 s after an answer, without "ei luna" |

`luna.py` is what will be around the model in the brain: how the lines are read, what is settled without asking the
model (a doubtful line, half a speech), the tools, the instructions and the shortcut. It is the same for every
candidate. In `cases.jsonl`, the `kind` of a `play_music` came later, with the brain: the candidates did not have it, and its
absence is right. **The tools are not real**: the model asks for them and gets a ready answer; nothing is opened, played or
turned off.

## How it is scored

- **right**: the tools and the arguments are the expected ones, with nothing else, over up to 3 turns. Looking at the
  clock or at the list of reminders before doing the right thing is not an error, only slower. Where a question
  or talk is expected, there is no tool; the text is checked only for what can be checked by a program (the 136 of
  17 × 8, a "não" where Luna cannot do it, a question mark), so **the quality of the talk is not measured**.
- **in the first turn**: the same, without giving the model a second turn. The brain wants to answer simple actions with
  a ready sentence, and this says how much that would lose.
- **with the shortcut**: whole sentences with a single meaning do not get to the model. The shortcut was written with
  these cases in sight, so this column flatters it.
- **undue actions**: it did something that was not asked for. A wrong number is an error, not an undue action.
- **risky**: undue, and of the kind that cannot be undone. The program asks before doing those anyway.
- **only talk**: a tool was expected, and it said something that is not a question and called nothing. The worst way to
  fail by voice: whoever hears "aumentei" thinks that it is done.
- **to decide**: from the request to the end of the first turn, with the instructions already in the cache.

`run.py` never looks at the expected answer to decide when to stop.

- An answer that hits the limit of tokens is wrong, even where nothing had to be said: Gemma 4 12B, without reasoning,
  loops in silence in some of the TV cases, for 7 s.
- Every round asks the same 160 cases, with other seeds. The interval counts 160 cases, not 160 times the rounds.
- Rounds 1 to 3 used a single seed for all the cases of a round, which makes a round a single draw: rounds 2 and 3 came
  out almost the same. From round 4 on (and in all of Flash Next) each case has its own. The first ones were kept.
- The cases, the instructions and the score were written by the same hand, and the instructions were only changed after
  a first draft, tried on a few models; from there on they were the same for all 14. They say which model is better at
  this, not how often Luna will be right in a real home.

## Reasoning

`--think` lets a model reason as much as it wants. Of the ones that can turn it off, all that were tried got better with
it, and slower. What goes after ` -- ` goes to `llama-server`, and that is how the reasoning gets a limit:

```powershell
uv run python run.py --think --round 4 --run think-b100-4 gemma-4-12b -- --reasoning-budget 100
```

Cut in the middle, Gemma sometimes writes the call of a tool as text. With a sentence before the cut, in
`LLAMA_ARG_THINK_BUDGET_MESSAGE` ("Enough. Now I answer, calling the tool if one is needed.", between two line
breaks), it does not: those are the "at most" rows of the results; the other one is "cut".

Three changes to `qwen4-35b`, 2 rounds each, with the seeds of rounds 4 and 5:

- `--reasoning-effort low` (the default is high): it thinks less, and the slow answers take half of the time.
- `--spec-type draft-mtp`: it guesses the next tokens with a layer that is already in the file. From 62 to 85 tokens/s,
  for 1 GiB more on the GPU and 0.5 GiB more of RAM, by what llama.cpp says.
- `--temperature 1.0 ... -- --top-k 20 --min-p 0`, what its page recommends: better alone, and not with the other two.

From 1 to 5 errors in 320 answers in all of them: too close to say which one is right more often. None of the 1600
answers had an undue action. The first two together were also measured with the ear open and with little RAM (one more
round each, in the results, and the table below).

## Next to the ear, and in Ollama

- The `think-ear-*` rounds had `luna_engine --protocol --text` open, hearing speech in real time.
- `run_ollama.py` asks the same cases to Ollama, with the same files and seeds: the same results and the same times.
- From the end of the speech to the decision, with a synthetic voice, `luna_engine` and the model open (8 requests each):

  | what was open | speech to text, median | speech to decision: median | slowest |
  |---|---|---|---|
  | the ear alone | 0.64 s | | |
  | with `qwen4-35b` | 0.62 s | 1.86 s | 2.11 s |
  | with `qwen4-35b`, only 12 GiB of RAM free before both | 0.67 s | 1.94 s | 3.70 s |
  | with `qwen4-35b`, low and MTP | 0.72 s | 1.72 s | 3.47 s |
  | with `qwen4-35b`, low and MTP, only 12 GiB free | 0.64 s | 1.56 s | 2.67 s |
  | with `gemma-4-12b`, 200 tokens at most | 0.73 s | 2.91 s | 5.17 s |

  With 12 GiB free, Windows took the ear out of the RAM, and the first request waited for it to come back (2.4 s to
  the text, 1.8 s with low and MTP); the others did not. The 3.47 s was the ear, that took 2.4 s to see that the
  speech was over. The low and MTP rows waited 8 s between requests, the others 25 s. Not measured: hours without being used, and how slow the other programs get.

## Running it

```powershell
uv run python download.py granite-4.2-8b
uv run python run.py --quick granite-4.2-8b
uv run python run.py granite-4.2-8b
uv run python score.py
uv run python score.py --errors granite-4.2-8b
```

`download.py` pins the revision of each model and the version of llama.cpp, checks every SHA-256, and stops before the
disk has less than 20 GB free. The models go to `models/llm/`, which is not in git, and so does nothing in `out/`.
The brain itself, with its own instructions and code, goes through the same cases (in PowerShell 7, at the root):

```powershell
mkdir brain\brain_bench\out\brain-1
target\release\luna_brain.exe --cases brain\brain_bench\cases.jsonl > brain\brain_bench\out\brain-1\qwen4-35b.jsonl
# with the model for when there is little RAM: --cases brain\brain_bench\cases.jsonl small
# with a full long memory, the invented one of memory.txt: --cases brain\brain_bench\cases.jsonl memory
# what she would keep with nobody asking, which score_learn.py reads: --learn brain\brain_bench\learn_cases.jsonl
# and what is about it, which score.py does not read: --cases brain\brain_bench\memory_cases.jsonl memory
```

and then `uv run python score.py --run brain-1`.

Tests, with no model: `uv run pytest`.
