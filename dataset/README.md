# PatchBot training data

Use **train.txt** to train and **valid.txt** to measure loss on newer patches. Each line contains a game tag, one space, and one short change, bug description, or balance summary. Some lines combine an ability or character heading with the change below it. Both files are shuffled, with no header or blank lines.

## Reading the files in C

Each byte is one ASCII character. The training vocabulary contains 94 distinct bytes including LF. Use a 128-entry output layer for direct ASCII indexing, or build a compact mapping from the training set. Every validation byte occurs in training.

- The longest line is 255 bytes before LF. Use at least 257 bytes for fgets to include LF and the terminating null. A 512-byte buffer works well.
- For next-character training, pair each character with the one immediately after it. Keep the newline as a record boundary. If you sample from the flat file, a 256-character window plus its final target needs 257 consecutive bytes.
- To generate, start with a newline and a prefix such as `<VAL> Fixed an issue where ` and stop on the next newline. Tags are ordinary characters.
- For equal game exposure, sample a game uniformly and then sample a line within it. Uniform file sampling favors League and Minecraft.

| Prefix | Training lines | Validation lines |
| --- | ---: | ---: |
| `<MC>` | 17,678 | 1,989 |
| `<LOL>` | 25,940 | 2,888 |
| `<VAL>` | 4,607 | 513 |
| Total | 48,225 | 5,390 |

## Coverage on 2026-12-18

| Publisher index | First date | Last date | Fetched | Contributing | Validation begins |
| --- | --- | --- | ---: | ---: | --- |
| [Minecraft Java](https://launchercontent.mojang.com/v2/javaPatchNotes.json) | 2018-07-18 | 2026-12-17 | 433 | 411 | 2026-06-23 |
| [Minecraft Bedrock](https://launchercontent.mojang.com/v2/bedrockPatchNotes.json) | 2021-06-09 | 2026-12-08 | 83 | 79 | 2026-09-15 |
| [League of Legends](https://www.leagueoflegends.com/en-us/news/tags/patch-notes/) | 2019-01-08 | 2026-12-08 | 179 | 179 | 2026-03-31 |
| [Valorant](https://playvalorant.com/en-us/news/tags/patch-notes/) | 2020-04-21 | 2026-12-01 | 156 | 155 | 2026-05-12 |

These figures cover all entries linked from the four English indexes at collection time. Older releases and unlisted patches may be missing. Minecraft includes snapshots, prereleases and release candidates. Of 851 fetched pages, 27 supplied no unique eligible rows. Some were brief announcements or repeated fixes.

## Preparation and limitations

The extractor selected short list items, selected change paragraphs, balance summaries and stat rows from the publishers' HTML. It stripped markup and issue references, standardized arrows to ->, normalized punctuation to ASCII, and filtered promotional, code-heavy and long entries. No generated examples were added. Each body is 12 to 249 characters. Automated parsing can leave fragments, missing context or a misplaced heading. A Minecraft issue title may describe a bug in the present tense.

Deduplication kept the first occurrence of each change after ignoring game tags, case, punctuation and spaces. This removed 5,788 repeated candidates. Each archive's most recent whole patches supply about 10% of its lines for validation. The split keeps each source page on one side. Similar wording and related snapshots may still occur on both sides. Rows were shuffled separately with seed 4242.

## Tracing a line

- **lines.tsv.gz** maps each one-based line number and split to a source ID and the section headings available during extraction.
- **sources.tsv** maps each source ID to its game, archive, date, title, URL, kept and candidate counts, SHA-256 of the downloaded page or JSON, and split.

Both metadata tables use tab-delimited CSV quoting. They are optional for training. Original patch text belongs to its respective publishers, Mojang/Microsoft and Riot Games. The package does not confer redistribution rights.
