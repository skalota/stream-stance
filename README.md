# stream-stance

Estimating Twitch streamers' political stance from their VOD transcripts with an LLM.

The hard part is that a lot of streaming is *reaction content*. A streamer who
plays a clip of a politician isn't expressing that politician's view. The
model is asked to score **the streamer's own stance** (agreeing, mocking,
endorsing) on four issue axes, and to say "no stance" when there isn't one.
The pipeline then rolls those chunk-level judgments up into per-streamer
profiles with honest uncertainty.

![Estimated stance for 23 streamers](docs/profiles.png)

## Results from the full run

| | |
|---|---|
| Channels in the transcript site's sitemap | 594 (15,556 VODs) |
| English-language channels | 306 (8,363 VODs, mid-2024 to mid-2026) |
| Political chunks collected (≤ 50 per streamer) | 6,145 from 279 streamers |
| Chunks where the model found a stance | 826 (13.4%) |
| Streamers with 10+ stance chunks (reported above) | 23 |
| Scoring cost | about $48 (≈ 0.8¢ per chunk) |

Three openly political streamers are named as a sanity check; everyone else is anonymized.

| Streamer | Stance chunks | Composite (95% interval) | Where the evidence came from |
|---|---|---|---|
| HasanAbi | 47 | **79.7** (76.7–82.6) | mostly foreign policy (37), social/cultural (14) |
| Asmongold (zackrawrr) | 37 | **56.6** (49.5–63.7) | mostly social/cultural (27), economic (8) |
| AgendaFreeTV | 23 | **26.0** (19.0–33.0) | foreign policy only (23) |

The three land in clearly separated places, and their intervals don't overlap.
The full table, with the other 20 anonymized, is in [results/profiles_public.csv](results/profiles_public.csv).

## How it works

```
sitemap ──► manifest ──► transcripts ──► 45s chunks ──► word prefilter ──► LLM stance ──► profiles
            + language    (cached)        + context      (≥ 2 distinct      (structured     (per chunk,
            + est. date                                    political terms)   JSON)           then per streamer)
```

1. **Manifest** ([source.py](stance/source.py)): parse the transcript site's
   sitemap into a list of VODs. Detect each streamer's language from a few KB of
   one transcript, using an HTTP Range request so the whole file isn't downloaded.
2. **Dates without scraping every page** ([dating.py](stance/dating.py)): the
   sitemap has no dates. Twitch VOD IDs increase over time, so the pipeline
   fetches real upload dates for 200 VODs spread across the ID range, then
   interpolates the other ~15,000. A holdout check (fit on 80% of those 200,
   measure on 20%) reports how many days off the estimate is.
3. **Event-first sampling** ([pipeline.py](stance/pipeline.py)): most streamers
   rarely talk politics, so for each streamer, VODs closest to big news days
   (the July 2024 assassination attempt, the debates, Election Day, the
   inauguration...) are fetched first, until 50 political chunks are found.
4. **Chunk and prefilter** ([chunking.py](stance/chunking.py)): merge transcript
   segments into ~45 second chunks, attach the neighbouring chunks as context,
   and keep only chunks with 2+ *distinct* political terms.
5. **Score** ([llm.py](stance/llm.py)): the model scores each chunk on four
   axes (economic, social/cultural, immigration, foreign policy; 0 = right,
   100 = left). Each axis gets a confidence and a quoted piece of evidence, or
   null if there's no stance on that axis. Responses must match a JSON schema.
   An optional cheap gate model can screen chunks first, and a pairwise mode
   compares two chunks in both orders to cancel position bias.
6. **Profile** ([profiles.py](stance/profiles.py)): confidence-weighted
   composite per streamer, a 95% interval, per-axis means, a "not enough
   evidence" flag, and a "heterodox" flag when the axes disagree so much that
   one number would mislead.

Every stage is resumable: results are saved as they go, and re-runs skip finished work.

## What the data taught me

**Teaching the model what "50" means.** In early test runs, the model used 50
as a stand-in for "I'm not sure," so a 50 could mean either "centrist" or "no
idea." We rewrote the instructions: if there's no clear stance, leave the score
blank, and save 50 for a genuinely moderate or centrist position. The prompt
now says: *"50 means a genuinely moderate or balanced position… Never use 50
to mean 'can't tell'."* It worked. In the full run, the model gave 50 only 4
times out of 819 scores. A natural next step is the pipeline's pairwise mode:
instead of asking for a number, show the model two clips and ask which streamer
is further left. LLMs tend to be more consistent at comparisons than at exact
numbers.

**Gamers say "vote" a lot, and not about elections.** The word filter decides
which chunks are worth paying the LLM to read, and its first version flagged
far too much. Streamers say "vote" while picking the next map in a Call of
Duty lobby, and "woke" as in "I just woke up." Words that looked like obvious
political signals turned out not to be. So we kept refining the word list, and
made the filter require **two different political words** in the same chunk
before anything gets sent to the model. A map vote alone no longer gets
through; "vote" next to "tariffs" or "Trump" does. Fewer junk chunks means less
time, less money and cleaner results.

After finishing the analysis and generating scores, we used the results to
improve the word list further, cutting words that almost never led to a real
stance, like "woke," "npc" and "swamp." That improved list is what's in
[political_terms.txt](stance/political_terms.txt). On our scored data it would
have cut **44% of LLM calls while keeping 87% of the chunks with a stance**
(measured on the same data we used to choose the cuts).

**A save step was quietly multiplying the data.** The original notebook saved
its whole in-memory results table after each batch, and that table already
held the earlier batches. The results table ended up with 25,395 rows for 6,145
chunks, and the median streamer was counted 6 times over. That made sample sizes
look 6x bigger and intervals look narrower: 71 streamers cleared a "10
observations" bar, but only 24 really did. [store.py](stance/store.py) only
appends rows whose key isn't saved yet, and a test re-saves a growing table to
prove it.

**One comment can pull in two directions.** Political views don't always line
up on a single left-right line. A streamer can be pro-workers' rights and
anti-immigration in the same breath. So the model scores every chunk on four
separate axes (economic, social/cultural, immigration, foreign policy) and is
told never to blend them. Profiles keep a score for each axis, and flag a
streamer as "heterodox" when their axes disagree so much that one overall
number would be misleading.

That raised a counting problem: a 45-second clip that touches all four axes is
still just one clip. The overall score counts it once, not four times, so a
single wide-ranging rant can't make a streamer look more certain than the
evidence supports. A test checks this.

## Limits, said plainly

- **No human gold set yet.** Face validity (the named streamers land where
  you'd expect relative to each other) is not accuracy. The next step is a
  hand-coded sample with inter-coder reliability (Krippendorff's α) and
  model–human agreement.
- **72% of axis scores are left of center.** That could be the population of
  streamers who talk politics on stream, or a model lean. The data can't tell
  them apart. Anchoring with pairwise comparisons against known positions would.
- **Event-heavy sampling** shows how streamers react to big news, not their
  everyday content.
- **Transcripts are automatic speech recognition**, so sarcasm, chat
  interaction and on-screen content are invisible.
- **Some profiles rest on one axis** (AgendaFreeTV is foreign policy only).

## Why only three names

This is political profiling of real people, so the published results are
limited on purpose. Only channels whose politics are their public brand are
named. The other 20 are anonymized, the 138 streamers with no scoreable stance
at all aren't listed, and no transcript text is redistributed. A score is a
summary of what a model inferred from a sample of clips. It isn't a fact about
a person, and it shouldn't be treated as one.

## Run it

```bash
pip install -r requirements.txt
ant auth login              # or set ANTHROPIC_API_KEY
python -m stance manifest
python -m stance chunks --top 50
python -m stance score --dry-run          # how many chunks, no API calls
python -m stance score --limit 200
python -m stance profile
python -m pytest
```

Data lands in `data/` (git-ignored). The results above were produced with
`claude-sonnet-4-5`. The code defaults to `claude-sonnet-5-5` for scoring and
`claude-haiku-5-5` for the optional gate. A new model needs its own
re-validation (how it uses the scale can change between models), which is
what [validate.py](stance/validate.py) is for. For a large run, the Message
Batches API would halve the cost.
