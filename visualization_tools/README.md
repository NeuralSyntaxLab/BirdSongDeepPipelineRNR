# Visualization tools

## `embedding_explorer.py`: hover over the embedding space and see each segment's spectrogram

Embeds annotated segments with a trained run's encoder, then projects them to 2-D with UMAP. In the interactive plot,
hover over a dot and you see:

- the segment's spectrogram, with its onset and offset marked
- its parent wav file name, label, bird and times
- its acoustic features: duration, peak frequency, spectral centroid, Wiener entropy and level

You can colour the dots by label, by bird or by any of those acoustic features. That shows which acoustic property
each region or axis of the embedding follows.

### Quick start: one config file

Everything below can be set in one JSON file. Copy [example_config.json](example_config.json), edit it, and run:

```bash
python visualization_tools/embedding_explorer.py --config my_config.json
```

With the default `"mode": "auto"`, the command builds the explorer dir if `explorer_dir` has no `coords.npy` yet (the
embedding takes a while), then opens the viewer. The next run with the same file only opens the viewer. Set
`"rebuild": true` to build again.

| key | meaning |
|---|---|
| `mode` | `auto` (default), or only one step: `build`, `project`, `view`, `export` |
| `explorer_dir` | where the explorer dir is written (build) or read (the other steps). Set it, or `auto` rebuilds on every run |
| `rebuild` | `true` forces a new build in `auto` mode |
| `run_dir`, `annotations`, `audio_root`, `dates`, `seed` | shared settings: each step takes the ones it knows |
| `build` | the options of `build`, with `_` instead of `-` (`feature_band_khz`, `verified_only`, ...) |
| `projection` | the UMAP / t-SNE / PCA options (`projection`, `n_neighbors`, `min_dist`, `metric`, `fit_max`); used by build and project |
| `view` | the options of `view` (`color_by`, `labels`, `birds`, `max_points`, `window_s`, ...) |
| `export` | `annotations` (the JSONs to correct) and `out_dir`; also used by `e` in the viewer |

A key set to `null` (or left out) uses its default. A key that starts with `_` is a comment. An unknown key stops the
run with a message. Relative paths are relative to the folder you run the command from. The sub-commands below still
work, but cannot be mixed with `--config`.

### 1. Build (needs the repo's torch environment, plus `pip install umap-learn`)

```bash
python visualization_tools/embedding_explorer.py build \
    --run-dir logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42 \
    --annotations "/Volumes/Extreme Pro/LY10RB/LY10RB_annotation_manual_annotation_merged_0712.json" \
    --audio-root "/Volumes/Extreme Pro" \
    --dates 2026-09-01:2026-09-07
```

The output goes to `<run-dir>/explorer/<bird>_step<N>_win<dur>s_<first-day>_to_<last-day>/` (`_all` without
`--dates`). It holds `segments.csv`, `files.csv` (now with each song's `date`),
`emb.npy`, `coords.npy` and `info.json`.

- `--audio-root` is the folder that stands in for the run's cluster `data_root` (`/home/labs/yardenc/vak/data`) on this
  machine. Files are also looked up by name under it.
- `--dates` keeps only the songs recorded on those days. Give single days (`2026-09-01`), inclusive ranges
  (`2026-09-01:2026-09-07`), or ranges with an open end (`2026-10-15:` or `:2026-09-07`). You can mix them:
  `--dates 2026-08-30 2026-09-16:2026-09-22`. The day is the annotation JSON's day key. Without `--dates` every annotated
  song is embedded. The number of days sets the time and memory: measured on an M3 laptop CPU, 50k segments
  (216 songs) took 5 minutes and about 0.9 GB of RAM, and the UMAP took one more minute.
- Preprocessing and windowing are the same as in `embed.py`. The segment embeddings match it to float16 precision.
  Only the windows that contain a segment are encoded.
- Other options: `--checkpoint`, `--features projector` (CosFace), `--verified-only`, `--holdout-only`,
  `--exclude-labels`, `--feature-band-khz 0.5 12`, `--view` (opens the viewer when done).
- To try other UMAP settings without re-encoding:
  `python visualization_tools/embedding_explorer.py project <explorer-dir> --n-neighbors 30 --min-dist 0.0`

### 2. View (needs only numpy, pandas, scipy, matplotlib and soundfile; no torch)

```bash
python visualization_tools/embedding_explorer.py view <explorer-dir>
```

| action | effect |
|---|---|
| hover | spectrogram + file name of the nearest dot |
| scroll | zoom in / out at the cursor |
| toolbar | box zoom, pan; `r` / home resets the view |
| click | prints the full wav path, onset, offset and label to the terminal |
| legend click | hide / show that syllable type (right click: show only that type; `a`: show all) |
| `n` | next colouring: label → bird → duration → peak freq → centroid → entropy → level |
| `l` | relabel lasso: draw around dots, type the new label, `enter` applies, `esc` cancels (`l` / `esc` again leaves) |
| `u` | undo the last relabel of this session |
| `b` | break lasso: draw around dots, then cut each selected segment into labelled sub-parts (see below) |
| `e` | export corrected annotation JSONs (see below) |

Viewer options: `--color-by`, `--labels 1 15` (start with only those syllable types shown; the others stay loaded and
come back with the legend or `a`), `--birds`, `--dates` (same syntax as in build), `--max-points` (default 200k dots drawn),
`--window-s` (spectrogram width, default 0.5 s), `--fmax-khz`, `--audio-root` (if the wav files moved).

### 3. Relabel segments

1. Press `l` to enter lasso mode. Draw a closed loop (a circle or any shape) around dots with the mouse. **Every**
   segment inside the loop is selected. This includes the syllable types hidden in the legend and the dots left out
   of the drawn `--max-points` subset. Only the birds and dates you chose with `--birds` / `--dates` are loaded, so
   only those can be selected. Scroll still zooms in lasso mode.
2. The selected dots get black rings, the hidden ones too. The status line below the plot shows how many are
   selected, their current labels, and how many of them are hidden. Type the new label. `enter` applies it, `esc`
   cancels, `backspace` deletes.
3. The dots are recoloured at once. Hovering a relabelled dot shows `label 7 (was 13)`. `u` undoes the last change of
   this session.

Every change is saved at once to `<explorer-dir>/relabels.csv`, with one row per changed segment: row, file name,
onset, offset, old label and new label. The viewer loads this file again the next time it opens, and `--labels` filters
by the new labels. To discard all your relabels, delete the file.

### 4. Break a segment into sub-parts

Use this when one annotated segment really holds several syllables, or a syllable plus noise.

1. Press `b` and draw a loop around dots, as for relabelling. Every segment inside the loop is selected, hidden ones too.
2. One editor window opens and steps through the selected segments in file order. It shows the segment's spectrogram
   with some context and the segment's own onset and offset (cyan dashed lines).
3. In the editor:

| action | effect |
|---|---|
| move the mouse | a dotted guide line follows the cursor |
| `c` | cut the segment at the guide line. A part is added to the right and selected. Cuts must be 1 ms apart |
| click | select the part under the cursor (yellow outline) |
| `x` or right click | remove the cut nearest to the cursor. The two parts join and keep the left label |
| `left` / `right` | select the previous / next part |
| `enter` | type a label for the selected part, `enter` again to accept, `esc` to cancel |
| `d` | mark the selected part as deleted (a gap or noise, not a syllable); `d` again keeps it |
| `r` | reset this segment: no cuts, its current label |
| `n` / `p` | next / previous segment. After the last one the window closes |
| `esc` / `q` / close the window | finish. Everything is already saved |

New parts start with the label of the part they were cut from.

Edits are saved to `<explorer-dir>/splits.csv` (one row per part: parent segment, onset, offset, label, deleted). A
broken-up segment is marked with a red ring in the map. Hovering it shows its parts, e.g.
`BROKEN UP into 3 parts: 4 | 77 | x`. The viewer loads `splits.csv` again next time. To undo a split, open the segment
again and press `r`: a segment back in its original state is removed from `splits.csv`.

The dot in the map is not moved or split, because the parts have no embedding yet. Export the JSONs and build again to
see the parts as dots. A relabel of a whole segment does not change the labels of its parts.

To write the corrected labels and the broken-up segments into the annotation JSONs, press `e` in the viewer or run:

```bash
python visualization_tools/embedding_explorer.py export <explorer-dir> [--annotations A.json ...] [--out-dir D]
```

This writes copies of the annotation JSONs listed in `info.json` (or of the ones given with `--annotations`, if the
build ran on another machine) to `<explorer-dir>/relabeled_annotations/`. Segments are matched by file name, onset and
offset. A broken-up segment is replaced by its parts, in time order, without the deleted ones (a segment with every
part deleted disappears). Integer labels stay integers. The original JSONs are never changed.

### Memory and speed

- No spectrograms are stored. The hovered segment's slice of audio is read from its wav when you hover, which takes
  about 20 ms. The last 128 spectrograms are cached, about 40 MB.
- The viewer holds only the 2-D coordinates and the segment table. With 50k segments it used about 270 MB.
- The build processes one song at a time. It writes the embeddings straight to a memory-mapped `emb.npy` (float16).
  It fits the scaler, PCA and UMAP on at most `--fit-max` segments (default 100k) and transforms the rest in chunks.
- Hovering redraws only the highlight ring and the spectrogram panel (blitting). The scatter is not redrawn, so the
  view stays responsive with hundreds of thousands of dots.

## `head_label.py` and `head_label_gui.py`: label a bird's songs with a trained head

`head_label.py` (repo root) labels new recordings of one bird. It uses a small per-bird classifier ("head") on top of
a trained run's frozen encoder.

1. **Train the head** (only when you give annotation JSONs). The bird's annotated segments are embedded with the
   encoder: the mean of the frame embeddings over each segment, with the same windowing as `embed.py`. A logistic
   regression is fitted on them. Labels above 996 (997–999) are left out, as in training, and so are labels with fewer
   than `--min-count` (10) segments. 20 % of the songs are held out and scored, then the head is refitted on all of
   them.
2. **Label.** For each day in `--dates`, the bird's wavs are segmented with the energy segmenter of
   `zero_shot_label.py`. Each segment is classified by the head, and one annotation JSON in the lab's format is
   written.

### The GUI

```bash
python visualization_tools/head_label_gui.py [--config visualization_tools/head_label_config.json]
```

Pick the **model run dir**. A checkpoint is optional: the default is the run's `best_*.pt`. Then pick the **birds
data dir**, the folder that holds the bird folders. The **Bird** list fills from it, and then the **days** list fills
from the bird's day folders. Select days, or type ranges such as `2026-11-16:2026-11-30`.

A status line says whether a head for that bird already exists in the run:

- **green**: a head was found, with its scores.
- **red**: no head yet. Add annotation JSON(s) to train one.
- **orange**: the head will be (re)trained from the annotation JSONs you added.

**Run** starts `head_label.py` in a separate process, so the window stays responsive, and streams its log. **Stop**
kills that process. **Save config** and **Load config** write and read the same JSON that `--config` takes.

### Command line

```bash
# train a head for RO from its annotations, then label two weeks
python head_label.py --run-dir logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42 --bird RO \
    --data-dir "/Volumes/Extreme Pro" \
    --annotations "/Volumes/Extreme Pro/RO/RO_annotation_RO_nadave_haya_merged_07122026.json" \
    --dates 2026-11-28:2026-12-07

# later: reuse the head (found by bird name), mark segments with confidence below 0.5 as 999
python head_label.py --run-dir logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42 --bird RO \
    --data-dir "/Volumes/Extreme Pro" --dates 2026-12-08 --min-confidence 0.5

python head_label.py --config visualization_tools/head_label_config.json   # all of it in one file
```

**Data layout.** The wavs are looked up under `<data-dir>/<bird>/<day folder>/**.wav`.

- Day folders are named `2026-09-15` or `RO_2026-09-15`; two folders for the same day are merged.
- Files under a `no_song` folder and `._*` files or folders below the day folder are skipped.
- `--data-dir` can also be the bird folder itself.

**Head.** The head is saved in `<run-dir>/heads/<bird>/` (or `--head DIR`). It holds:

- `head.npz`: the weights.
- `head.json`: the bird, the checkpoint, features, windowing, segmentation, label type, classes and training songs.
- `metrics.json` and `per_class.csv`: the held-out scores.

When you label without `--annotations`, the head is looked up in `--head` if you give it (and only there), else in
`<run-dir>/heads/<bird>/`. A head trained for another bird is refused unless you pass `--allow-other-bird`.
Labelling always uses the head's own checkpoint, windowing and segmentation settings. A different `--checkpoint` is
refused.

Retraining replaces the head. The new files are written to a temporary folder first and then moved in, and the
previous head's files are kept in `head.prev/`.

Training pools the annotated segments over frames `[floor(onset), ceil(offset) + 1)`, like `embed.py`. Labelling
pools the detected segments over their frames `[f0, f1)`, like `zero_shot_label.py`.

`metrics.json` reports two kinds of score:

- `acc` / `macro_f1`: on the annotated segments of the held-out songs.
- `e2e_acc`: on the energy-detected segments of the same songs, which is how labelling sees them. The true label of a
  detected segment is the majority label of the frames it covers. `seg_frame_precision` / `recall` compare the
  detected segments with the annotated ones, frame by frame.

**Output.** The output goes to `--output`, or by default to `<head>/labels/<bird>_head_<first-day>[_to_<last-day>].json`.
An existing file is overwritten only with `--overwrite`. The file follows the lab's format, the same as
`RO_auto_1711.json`:

```json
{"2026-11-18": [{"file_name": "RO_2026-11-18T03-02-11.123456+00-00_song_1234.wav", "human_verified": false,
                 "segments": [[0.402, 0.424, 1, 0.8479], [0.556, 0.578, 61, 0.9132]]}]}
```

- Each segment is `[onset_s, offset_s, label, confidence]`.
- Labels keep the annotations' type (integers).
- Songs with no detected segment are kept with `"segments": []`; `--skip-empty` leaves them out.
- With `--min-confidence`, low-confidence segments get `--unknown-label` (999, which training ignores), or are removed
  with `--low-confidence drop`.

| config key / flag | meaning |
|---|---|
| `run_dir`, `checkpoint` | the trained encoder (default checkpoint: `best_*.pt`) |
| `bird`, `data_dir`, `dates` | what to label (`dates`: days or `FROM:TO` ranges) |
| `output`, `overwrite`, `head` | where to write; head dir (default `<run_dir>/heads/<bird>`) |
| `annotations`, `train_dates`, `verified_only`, `exclude_labels` | train / retrain the head from these songs |
| `max_train_songs` (400), `test_frac` (0.2), `min_count` (10), `C` (1.0), `balanced`, `no_refit`, `train_only` | head training |
| `min_confidence` (0), `low_confidence` (`unknown`/`drop`), `unknown_label` (999), `skip_empty`, `max_songs`, `allow_other_bird` | labelling |
| `band_hz`, `alpha`, `min_dur_ms`, `min_gap_ms` | energy segmentation (default: the head's, else `zero_shot_label.py`'s) |
| `features`, `context_s`, `legacy_window` | encoder output and windowing used when training a head |
| `device` (`null` = cuda if available, else cpu), `threads`, `num_workers`, `batch_windows`, `seed` | misc |

**Speed.** On a laptop CPU, a song takes about 1.5–2 s (measured: 60 songs in 1.5 min). Training on 400 songs
takes about 10 min, and labelling a 170-song day about 5 min.
